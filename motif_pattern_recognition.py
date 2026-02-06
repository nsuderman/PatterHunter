import os
import time
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
import gc
import io
import csv
from datetime import datetime as dt
from typing import List, Literal
from collections import defaultdict
import numpy as np
import pandas as pd
import pickle
from sqlalchemy import create_engine, text
import logging
from psycopg2.extras import execute_values
import argparse
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from torch.amp.autocast_mode import autocast
from torch.utils.data import Dataset, DataLoader
import warnings
import sys
from dotenv import load_dotenv
import pytz
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor

from logger.logger import logger
from utilities.redis_job_tracker import JobTracker

warnings.filterwarnings("ignore")

def z_normalize(ts):
    if ts.ndim == 1:
        return (ts - np.mean(ts)) / (np.std(ts) + 1e-8)
    else:
        means = np.mean(ts, axis=1, keepdims=True)
        stds = np.std(ts, axis=1, keepdims=True)
        return (ts - means) / (stds + 1e-8)

def resample_series(series, target_len):
    x_old = np.linspace(0, 1, len(series))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, series)

def detrend(x):
    if len(x) < 3: return x
    t = np.arange(len(x))
    slope, intercept = np.polyfit(t, x, 1)
    return x - (slope * t + intercept)

def safe_log_prices(price_series: np.ndarray) -> np.ndarray:
    price_series = np.maximum(price_series, 1e-8)
    log_prices = np.log(price_series)
    log_prices[~np.isfinite(log_prices)] = 0.0
    return log_prices

def extract_subsequences(price_series, windows, common_len=None, dates=None):
    log_price = safe_log_prices(price_series)
    data_tensor = torch.from_numpy(log_price).float()
    subsequences = []
    for m in windows:
        if len(data_tensor) < m: continue
        subs = data_tensor.unfold(0, m, 3)
        subs_np = subs.numpy()
        subs_detrended = np.array([detrend(sub) for sub in subs_np])
        subs_norm = z_normalize(subs_detrended)
        for i in range(len(subs_norm)):
            raw_sub = subs_norm[i]
            if common_len:
                final_sub = resample_series(raw_sub, common_len)
                if not np.isfinite(final_sub).all(): continue
            else:
                final_sub = raw_sub
            sub = {"m": m, "start_idx": i * 3, "data": final_sub.astype(np.float32), "original_len": m}
            if dates is not None:
                sub["start_date"] = str(dates[i * 3])
                sub["end_date"] = str(dates[i * 3 + m - 1])
            subsequences.append(sub)
    return subsequences

def is_strong_upward_move(subs, prices, min_pattern_gains, max_pattern_gains, gain_days=30):
    log_prices = safe_log_prices(prices)
    returns = np.diff(log_prices)
    total_len = len(returns)
    strong_subs = []
    today = dt.now().date()
    for sub in subs:
        start_idx = sub["start_idx"]
        m = sub["m"]
        end_idx = start_idx + m - 1
        end_date = pd.to_datetime(sub["end_date"]).date()
        if (today - end_date).days < gain_days:
            sub["future_30d_gain"] = 0.0
            strong_subs.append(sub)
        elif end_idx + gain_days < total_len:
            future_ret = np.sum(returns[end_idx + 1 : end_idx + gain_days + 1])
            gain = np.exp(future_ret) - 1
            if min_pattern_gains <= gain <= max_pattern_gains:
                sub["future_30d_gain"] = gain
                strong_subs.append(sub)
    return strong_subs

def extract_strong_moves_only(symbol, prices_list, dates_list, windows, min_pattern_gains, max_pattern_gains):
    prices = np.array(prices_list, dtype=np.float64)
    dates = np.array(dates_list)
    subs = extract_subsequences(prices, windows, common_len=64, dates=dates)
    for s in subs: s["symbol"] = symbol
    return is_strong_upward_move(subs, prices, min_pattern_gains, max_pattern_gains)

def compute_batch_matches_radius(query_batch, candidate_batch, query_indices, cand_indices_start, query_meta_tensor=None, cand_meta_tensor=None, chunk_size=16384, threshold=0.31):
    device = query_batch.device
    B, L = query_batch.shape
    N = candidate_batch.shape[0]
    all_q, all_m, all_d = [], [], []
    q_sym, q_len, q_start = (query_meta_tensor[:, 0].unsqueeze(1), query_meta_tensor[:, 1].unsqueeze(1), query_meta_tensor[:, 2].unsqueeze(1)) if query_meta_tensor is not None else (None, None, None)
    for i in range(0, N, chunk_size):
        cand_chunk = candidate_batch[i : i + chunk_size]
        with autocast(device_type="cuda"):
            dots = torch.matmul(query_batch, cand_chunk.T)
            dists = torch.sqrt(2.0 * torch.clamp(1.0 - dots / L, min=0.0))
        dists = dists.to(torch.float32)
        if q_sym is not None and cand_meta_tensor is not None:
            c_chunk_meta = cand_meta_tensor[i : i + cand_chunk.shape[0]]
            c_sym, c_start = c_chunk_meta[:, 0].unsqueeze(0), c_chunk_meta[:, 2].unsqueeze(0)
            exclusion_mask = (q_sym == c_sym) & (torch.abs(q_start - c_start) < (q_len // 2))
            dists[exclusion_mask] = float("inf")
        valid_mask = dists < threshold
        match_idxs = valid_mask.nonzero()
        if match_idxs.shape[0] > 0:
            ql, cl = match_idxs[:, 0], match_idxs[:, 1]
            all_q.append(query_indices[ql]); all_m.append(cand_indices_start + i + cl); all_d.append(dists[ql, cl])
    return (torch.cat(all_q), torch.cat(all_m), torch.cat(all_d)) if all_q else (torch.tensor([], device=device, dtype=torch.long), torch.tensor([], device=device, dtype=torch.long), torch.tensor([], device=device, dtype=torch.float32))

def process_batch_gpu(query_batch_cpu, query_indices, candidate_data_cpu, candidate_meta_tensor, query_meta_tensor=None, distance_threshold=0.31, max_cand_vram_chunk=500000):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.cuda.empty_cache(); gc.collect()
    queries, q_indices, q_meta = torch.tensor(query_batch_cpu, device=device), torch.tensor(query_indices, device=device), torch.tensor(query_meta_tensor, device=device)
    candidate_data_cpu, candidate_meta_tensor = torch.from_numpy(candidate_data_cpu), torch.from_numpy(candidate_meta_tensor)
    all_q_out, all_m_out, all_d_out = [], [], []
    total_candidates = candidate_data_cpu.shape[0]
    for start_cand in range(0, total_candidates, max_cand_vram_chunk):
        end_cand = min(start_cand + max_cand_vram_chunk, total_candidates)
        cand_chunk, cand_meta_chunk = candidate_data_cpu[start_cand:end_cand].to(device), candidate_meta_tensor[start_cand:end_cand].to(device)
        q_chunk_indices, m_chunk_indices, dists_chunk = compute_batch_matches_radius(queries, cand_chunk, q_indices, start_cand, query_meta_tensor=q_meta, cand_meta_tensor=cand_meta_chunk, threshold=distance_threshold)
        if len(q_chunk_indices) > 0:
            all_q_out.append(q_chunk_indices.cpu()); all_m_out.append(m_chunk_indices.cpu()); all_d_out.append(dists_chunk.cpu())
        del cand_chunk, cand_meta_chunk; torch.cuda.empty_cache()
    return (torch.cat(all_q_out).numpy(), torch.cat(all_m_out).numpy(), torch.cat(all_d_out).numpy()) if all_q_out else ([], [], [])

class AllSubsequencesDataset(Dataset):
    def __init__(self, all_subs=None, common_len=64, data_np=None, meta_list=None):
        self.common_len = common_len
        if data_np is not None: self.data_np, self.meta = data_np, meta_list
        else:
            self.data_np = np.empty((len(all_subs), common_len), dtype=np.float32); self.meta = []
            for i, item in enumerate(all_subs):
                d = item["data"]
                if len(d) != common_len: d = resample_series(d, common_len)
                self.data_np[i] = d; self.meta.append((item.get("symbol", "UNK"), item.get("m", 0), item.get("start_idx", 0), item.get("start_date"), item.get("end_date")))
        unique_syms = sorted(list(set(m[0] for m in self.meta))); sym_map = {s: i for i, s in enumerate(unique_syms)}
        self.meta_tensor = torch.tensor([[sym_map[m[0]], m[1], m[2]] for m in self.meta], dtype=torch.long)
    def __len__(self): return len(self.data_np)
    def __getitem__(self, idx): return torch.from_numpy(self.data_np[idx]), idx

class MotifEngine:
    def __init__(self, start_date="2010-01-01", min_pattern_gains=0.15, max_pattern_gains=3.0, break_out_gains=0.15, stock_limit=5000, windows=[30, 45, 60, 75, 90], motif_file=None, process_date=None, lookback=20, min_match_count=2, distance_threshold=0.31, validate_mode=False, dev_mode=False):
        self.start_date, self.min_pattern_gains, self.max_pattern_gains, self.break_out_gains, self.stock_limit, self.windows, self.motif_file, self.process_date, self.lookback, self.min_match_count, self.distance_threshold, self.validate_mode, self.dev_mode = start_date, min_pattern_gains, max_pattern_gains, break_out_gains, stock_limit, windows, motif_file, process_date, lookback, min_match_count, distance_threshold, validate_mode, dev_mode
        self.tracker = JobTracker(None, "motif_pattern_recognition")
        if self.process_date and not motif_file: self.motif_file = "motifs.pkl"
        else: self.motif_file = motif_file
        load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
        self.db_schema = "dev" if self.dev_mode else os.environ.get("DB_SCHEMA", "stock")
        self._conn_string = f"postgresql://{os.environ.get('DB_USER')}:{os.environ.get('DB_PASSWORD')}@{os.environ.get('DB_HOST')}/{os.environ.get('DB_NAME', 'stock')}"
        self._engine = create_engine(self._conn_string, connect_args={"options": f"-c search_path={self.db_schema},stock,public"}, pool_size=5, max_overflow=10)

    def run_scan(self):
        self.tracker.start()
        try:
            if self.motif_file is None: 
                for f in ["motifs.pkl", "motifs_validated.pkl"]: 
                    if os.path.exists(f): os.remove(f)
            
            run_discovery = self.motif_file is None or not os.path.exists(self.motif_file)
            
            if run_discovery:
                print("\n" + "═"*80 + "\n PHASE 1: DISCOVERY (Finding Candidate Motifs)\n" + "═"*80 + "\n")
                original_validate = self.validate_mode
                self.validate_mode = False
                self.init_db()
                self.symbols = self.get_large_cap_symbols()
                self.run_distributed_motif_search()
                self.validate_mode = original_validate
                self.motif_file = "motifs.pkl"
                if not self.validate_mode:
                    return self.process_motifs(current_window=self.lookback)
            
            if self.validate_mode:
                print("\n" + "═"*80 + "\n PHASE 2: VALIDATION (Calculating True Win Rate)\n" + "═"*80 + "\n")
                if not hasattr(self, "symbols") or not self.symbols:
                    self.init_db()
                    self.symbols = self.get_large_cap_symbols()
                self.run_distributed_motif_search()
                return self.process_motifs(process_date=self.process_date, current_window=self.lookback)

        except Exception as e:
            logger.error(f"Scan failed: {e}")
            self.tracker.finish(success=False)
            raise

    def init_db(self):
        print("DEBUG: Initializing DB...")
        with self._engine.begin() as conn:
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {self.db_schema}"))
            conn.execute(text("CREATE TABLE IF NOT EXISTS explosive_motifs (id BIGSERIAL PRIMARY KEY, symbol_a TEXT NOT NULL, window_a_days INTEGER NOT NULL, start_date_a DATE NOT NULL, end_date_a DATE NOT NULL, symbol_b TEXT NOT NULL, window_b_days INTEGER NOT NULL, start_date_b DATE NOT NULL, end_date_b DATE NOT NULL, dtw_distance FLOAT NOT NULL, future_30d_gain_a FLOAT NOT NULL, future_30d_gain_b FLOAT NOT NULL, discovered_at TIMESTAMP, pattern_a_id TEXT, pattern_b_id TEXT, CONSTRAINT unique_pair UNIQUE(symbol_a, start_date_a, symbol_b, start_date_b));"))

    def get_large_cap_symbols(self):
        print("DEBUG: Fetching symbols...")
        query = "SELECT symbol FROM stock.symbols_info WHERE market_cap > 1000000000 AND quote_type = 'EQUITY' ORDER BY market_cap DESC LIMIT " + str(self.stock_limit)
        with self._engine.connect() as conn: return pd.read_sql(query, conn)["symbol"].tolist()

    def run_distributed_motif_search(self):
        print("DEBUG: Starting search...")
        if self.validate_mode:
            self.min_pattern_gains = -1.0
            with open(self.motif_file, "rb") as f: raw = pickle.load(f)
            q_subs, seen = [], set()
            for m in raw:
                k = (m["symbol_a"], m["start_date_a"], m.get("window_a_days", m.get("window_a")))
                if k not in seen: seen.add(k); q_subs.append({"data": np.array(m["normalized_subseq_a"], dtype=np.float32), "symbol": k[0], "m": k[2], "start_idx": m.get("query_meta", [0,0,0])[2], "start_date": k[1], "end_date": m["end_date_a"]})
            q_ds = AllSubsequencesDataset(q_subs); q_np, q_meta_np = q_ds.data_np, q_ds.meta_tensor.numpy()
        
        stocks = [s for s in self.symbols if s != "GOOG"]; batch_size = 100
        all_res = []
        
        with ProcessPoolExecutor(max_workers=4) as ex:
            batches = [stocks[i:i+batch_size] for i in range(0, len(stocks), batch_size)]
            for b_idx, curr_syms in enumerate(batches):
                print(f"DEBUG: Processing batch {b_idx+1}/{len(batches)} ({len(curr_syms)} symbols)...")
                sql = "SELECT symbol, date, adj_close as close FROM stock.prices_daily WHERE symbol IN (" + ",".join([f"'{s}'" for s in curr_syms]) + ") AND date >= '" + self.start_date + "' ORDER BY symbol, date"
                with self._engine.connect() as conn: df_all = pd.read_sql(sql, conn)
                prices_dict = {s: (df_g["close"].values.astype(np.float64).tolist(), df_g["date"].values.tolist()) for s, df_g in df_all.groupby("symbol") if len(df_g) >= 300}
                if not prices_dict: continue

                data_list, meta_list, sub_cache = [], [], {}
                futures = {ex.submit(extract_strong_moves_only, s, p[0], p[1], self.windows, self.min_pattern_gains, self.max_pattern_gains): s for s, p in prices_dict.items()}
                for f in as_completed(futures):
                    res = f.result()
                    if res:
                        for s in res: sub_cache[(s["symbol"], s["start_idx"], s["m"])] = s.get("future_30d_gain")
                        meta_list.extend([(s["symbol"], s["m"], s["start_idx"], s["start_date"], s["end_date"]) for s in res]); data_list.append(np.stack([s["data"] for s in res]))
                
                if not data_list: continue
                data_np = np.concatenate(data_list); ds = AllSubsequencesDataset(data_np=data_np, meta_list=meta_list); meta_np = ds.meta_tensor.numpy()
                q_src, q_m_np, s_batch = (q_np, q_meta_np, 500) if self.validate_mode else (data_np, meta_np, 10000)

                for i in range(0, len(q_src), s_batch):
                    e = i + s_batch; q_out, m_out, d_v = process_batch_gpu(q_src[i:e], np.arange(i, min(e, len(q_src))), data_np, meta_np, query_meta_tensor=q_m_np[i:e], distance_threshold=self.distance_threshold)
                    for k in range(len(q_out)):
                        qm, mm = (q_ds.meta[q_out[k]] if self.validate_mode else ds.meta[q_out[k]]), ds.meta[m_out[k]]
                        res = {"distance": float(d_v[k]), "symbol_a": qm[0], "symbol_b": mm[0], "future_30d_gain_a": float(sub_cache.get((qm[0], qm[2], qm[1]), 1.0)), "future_30d_gain_b": float(sub_cache.get((mm[0], mm[2], mm[1]), 0.0)), "start_date_a": qm[3], "end_date_a": qm[4], "start_date_b": mm[3], "end_date_b": mm[4], "window_a_days": qm[1], "window_b_days": mm[1]}
                        if not self.validate_mode: res["normalized_subseq_a"] = data_np[q_out[k]].tolist()
                        all_res.append(res)
                if self.validate_mode and all_res: self.fast_to_sql(pd.DataFrame(all_res), "explosive_motifs"); all_res = []

        if not self.validate_mode: self.motifs = all_res; self.save_motifs("motifs.pkl")

    def fast_to_sql(self, df, table_name):
        if df.empty: return
        raw_conn = self._engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                temp = f"temp_{table_name}_{int(time.time())}"; cur.execute(f"CREATE TEMP TABLE {temp} (LIKE {table_name} INCLUDING ALL)"); output = io.StringIO(); df.to_csv(output, sep="\t", header=False, index=False); output.seek(0)
                cur.copy_expert(f"COPY {temp} FROM STDIN WITH (FORMAT CSV, DELIMITER \"\t\", NULL \"\")", output)
                cur.execute(f"INSERT INTO {table_name} SELECT * FROM {temp} ON CONFLICT DO NOTHING")
            raw_conn.commit()
        finally: raw_conn.close()

    def save_motifs(self, path): 
        with open(path, "wb") as f: pickle.dump(self.motifs, f)

    def process_motifs(self, current_window=10, process_date=None):
        print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--stock_limit", type=int, default=5000); parser.add_argument("--validate", action="store_true"); args = parser.parse_args()
    engine = MotifEngine(stock_limit=args.stock_limit, validate_mode=args.validate); engine.run_scan()
