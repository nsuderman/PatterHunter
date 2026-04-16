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
from torch.amp.autocast_mode import autocast
from torch.utils.data import Dataset, DataLoader
import warnings
import sys
from dotenv import load_dotenv
import pytz
from concurrent.futures import ProcessPoolExecutor, as_completed

from logger.logger import logger
from utilities.redis_job_tracker import JobTracker

warnings.filterwarnings("ignore")

# ————————————————————— Utilities (Standalone) —————————————————————


def z_normalize(ts):
    """
    Z-normalize a time series (or batch of time series).
    ts: (L,) or (N, L)
    """
    if ts.ndim == 1:
        return (ts - np.mean(ts)) / (np.std(ts) + 1e-8)
    else:
        means = np.mean(ts, axis=1, keepdims=True)
        stds = np.std(ts, axis=1, keepdims=True)
        return (ts - means) / (stds + 1e-8)


def resample_series(series, target_len):
    """
    Resample a 1D series to target_len using linear interpolation.
    """
    x_old = np.linspace(0, 1, len(series))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, series)


def detrend(x):
    """
    Remove linear trend from a time series using polynomial fit.
    """
    if len(x) < 3:
        return x
    t = np.arange(len(x))
    slope, intercept = np.polyfit(t, x, 1)
    return x - (slope * t + intercept)


def safe_log_prices(price_series: np.ndarray) -> np.ndarray:
    """Safely compute log prices, preventing zero/negative values."""
    price_series = np.maximum(price_series, 1e-8)  # prevent zero/negative
    log_prices = np.log(price_series)
    log_prices[~np.isfinite(log_prices)] = 0.0  # replace inf/nan with 0
    return log_prices


def extract_subsequences(price_series, windows, common_len=None, dates=None):
    """
    Extracts subsequences for given window sizes.
    If common_len is provided, resamples all subsequences to common_len.
    Returns a list of dicts.
    """
    log_price = safe_log_prices(price_series)
    data_tensor = torch.from_numpy(log_price).float()

    subsequences = []

    for m in windows:
        if len(data_tensor) < m:
            continue

        # Speed Optimization: Step of 3 instead of 1 reduces data by 66%
        # with minimal impact on geometric capture.
        subs = data_tensor.unfold(0, m, 3)
        subs_np = subs.numpy()
        subs_detrended = np.array([detrend(sub) for sub in subs_np])
        subs_norm = z_normalize(subs_detrended)

        for i in range(len(subs_norm)):
            raw_sub = subs_norm[i]

            if common_len:
                final_sub = resample_series(raw_sub, common_len)
                if not np.isfinite(final_sub).all():
                    continue
            else:
                final_sub = raw_sub

            final_sub = final_sub.astype(np.float32)

            sub = {
                "m": m,
                "start_idx": i * 3,  # Account for stride
                "data": final_sub.astype(np.float32),
                "original_len": m,
            }
            if dates is not None:
                sub["start_date"] = str(dates[i * 3])
                sub["end_date"] = str(dates[i * 3 + m - 1])
            subsequences.append(sub)

    return subsequences


def is_strong_upward_move(
    subs, prices, min_pattern_gains, max_pattern_gains, gain_days=30
):
    """
    Keep only subsequences that end with a strong upward move
    min_gain = 25%+, max_gain = 300% (to avoid dead stocks that 100x'd over years)

    Also keeps recent subsequences (where future gain is unknown) to act as live queries.
    """
    log_prices = safe_log_prices(prices)
    returns = np.diff(log_prices)  # daily log returns

    total_len = len(returns)

    strong_subs = []
    for sub in subs:
        start_idx = sub["start_idx"]
        m = sub["m"]
        end_idx = start_idx + m - 1

        if end_idx + gain_days < total_len:
            future_ret = np.sum(returns[end_idx + 1 : end_idx + gain_days + 1])
            gain = np.exp(future_ret) - 1

            if min_pattern_gains <= gain <= max_pattern_gains:
                sub["future_30d_gain"] = gain
                strong_subs.append(sub)
        else:
            sub["future_30d_gain"] = 0.0
            strong_subs.append(sub)

    return strong_subs


def extract_strong_moves_only(
    symbol: str, prices_list, dates_list, windows, min_pattern_gains, max_pattern_gains
):
    prices = np.array(prices_list, dtype=np.float64)
    dates = np.array(dates_list)

    subs = extract_subsequences(prices, windows, common_len=64, dates=dates)
    for s in subs:
        s["symbol"] = symbol
    strong = is_strong_upward_move(subs, prices, min_pattern_gains, max_pattern_gains)
    return strong


def compute_batch_distances_masked(
    query_batch,
    candidate_batch,
    query_indices,
    cand_indices_start,
    query_meta_tensor=None,
    cand_meta_tensor=None,
    chunk_size=4096,
):
    """
    Computes 1-NN distance, masking self-matches (i == j) AND trivial matches (exclusion zone).
    """
    device = query_batch.device
    B, L = query_batch.shape
    N = candidate_batch.shape[0]

    min_dists = torch.full((B,), float("inf"), device=device)
    best_matches = torch.full((B,), -1, dtype=torch.long, device=device)

    q_sym, q_len, q_start = None, None, None
    if query_meta_tensor is not None:
        q_rows = query_meta_tensor
        q_sym = q_rows[:, 0].unsqueeze(1)
        q_len = q_rows[:, 1].unsqueeze(1)
        q_start = q_rows[:, 2].unsqueeze(1)

    for i in range(0, N, chunk_size):
        cand_chunk = candidate_batch[i : i + chunk_size]

        with autocast(device_type="cuda"):
            dots = torch.matmul(query_batch, cand_chunk.T)
            dists = torch.sqrt(2.0 * torch.clamp(1.0 - dots / L, min=0.0))

        dists = dists.to(torch.float32)

        start_val = cand_indices_start + i
        c_idx = torch.arange(
            start_val, start_val + cand_chunk.shape[0], device=device
        ).unsqueeze(0)
        q_idx_global = query_indices.unsqueeze(1)
        mask = q_idx_global == c_idx
        dists[mask] = float("inf")

        if q_sym is not None and cand_meta_tensor is not None:
            c_chunk_meta = cand_meta_tensor[i : i + cand_chunk.shape[0]]
            c_sym = c_chunk_meta[:, 0].unsqueeze(0)
            c_start = c_chunk_meta[:, 2].unsqueeze(0)

            same_sym = q_sym == c_sym
            time_diff = torch.abs(q_start - c_start)
            overlap = time_diff < (q_len // 2)

            exclusion_mask = same_sym & overlap
            dists[exclusion_mask] = float("inf")

        chunk_min_dists, chunk_min_indices = dists.min(dim=1)
        update_mask = chunk_min_dists < min_dists
        min_dists[update_mask] = chunk_min_dists[update_mask]
        best_matches[update_mask] = chunk_min_indices[update_mask] + i

    return min_dists, best_matches


def compute_batch_matches_radius(
    query_batch,
    candidate_batch,
    query_indices,
    cand_indices_start,
    query_meta_tensor=None,
    cand_meta_tensor=None,
    chunk_size=16384,  # Increased from 2048 to saturate GPU
    threshold=0.45,
):
    """
    Computes ALL matches within radius (distance < threshold).
    Returns (query_indices, match_indices, distances) tensors.
    """
    device = query_batch.device
    B, L = query_batch.shape
    N = candidate_batch.shape[0]

    all_q_indices = []
    all_m_indices = []
    all_dists = []

    q_sym, q_len, q_start = None, None, None
    if query_meta_tensor is not None:
        q_rows = query_meta_tensor
        q_sym = q_rows[:, 0].unsqueeze(1)
        q_len = q_rows[:, 1].unsqueeze(1)
        q_start = q_rows[:, 2].unsqueeze(1)

    for i in range(0, N, chunk_size):
        cand_chunk = candidate_batch[i : i + chunk_size]

        with autocast(device_type="cuda"):
            dots = torch.matmul(query_batch, cand_chunk.T)
            # Use in-place operations where possible to save VRAM
            dists = torch.sqrt(torch.clamp(2.0 * (1.0 - dots / L), min=0.0))
            del dots  # Immediately free matrix multiplication results

        dists = dists.to(torch.float32)

        start_val = cand_indices_start + i
        c_idx = torch.arange(
            start_val, start_val + cand_chunk.shape[0], device=device
        ).unsqueeze(0)

        # Self-match mask
        dists[query_indices.unsqueeze(1) == c_idx] = float("inf")
        del c_idx

        if q_sym is not None and cand_meta_tensor is not None:
            c_chunk_meta = cand_meta_tensor[i : i + cand_chunk.shape[0]]
            c_sym = c_chunk_meta[:, 0].unsqueeze(0)
            c_start = c_chunk_meta[:, 2].unsqueeze(0)

            # Combined mask to save VRAM - avoid intermediate large boolean tensors
            dists[(q_sym == c_sym) & (torch.abs(q_start - c_start) < (q_len // 2))] = (
                float("inf")
            )
            del c_sym, c_start, c_chunk_meta

        valid_mask = dists < threshold
        matches_indices = valid_mask.nonzero()

        if matches_indices.shape[0] > 0:
            q_local = matches_indices[:, 0]
            c_local = matches_indices[:, 1]
            all_q_indices.append(query_indices[q_local].cpu())
            all_m_indices.append((cand_indices_start + i + c_local).cpu())
            all_dists.append(dists[q_local, c_local].cpu())
            del q_local, c_local

        del dists, valid_mask, matches_indices, cand_chunk

    if not all_q_indices:
        return (
            torch.tensor([], device=device, dtype=torch.long),
            torch.tensor([], device=device, dtype=torch.long),
            torch.tensor([], device=device, dtype=torch.float32),
        )

    # Return as CPU tensors to ensure VRAM is cleared
    res_q = torch.cat(all_q_indices)
    res_m = torch.cat(all_m_indices)
    res_d = torch.cat(all_dists)

    return res_q, res_m, res_d


def process_batch_gpu(
    query_batch_cpu,
    query_indices,
    candidate_data_cpu,
    candidate_meta_tensor,
    query_meta_tensor=None,
    distance_threshold=0.35,
    max_cand_vram_chunk=1000000,  # Reduced from 2,000,000 to save VRAM
):
    """
    Standalone function to process a batch on GPU.
    Optimized for massive candidate sets that exceed VRAM.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Force clear before starting
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()

    queries = torch.tensor(query_batch_cpu, device=device)
    q_indices = torch.tensor(query_indices, device=device)
    q_meta = torch.tensor(query_meta_tensor, device=device)

    candidate_data_cpu = (
        torch.from_numpy(candidate_data_cpu)
        if isinstance(candidate_data_cpu, np.ndarray)
        else candidate_data_cpu
    )
    candidate_meta_tensor = (
        torch.from_numpy(candidate_meta_tensor)
        if isinstance(candidate_meta_tensor, np.ndarray)
        else candidate_meta_tensor
    )

    all_q_out, all_m_out, all_d_out = [], [], []
    total_candidates = candidate_data_cpu.shape[0]

    for start_cand in range(0, total_candidates, max_cand_vram_chunk):
        end_cand = min(start_cand + max_cand_vram_chunk, total_candidates)
        cand_chunk = candidate_data_cpu[start_cand:end_cand].to(device)
        cand_meta_chunk = candidate_meta_tensor[start_cand:end_cand].to(device)

        q_chunk_indices, m_chunk_indices, dists_chunk = compute_batch_matches_radius(
            queries,
            cand_chunk,
            q_indices,
            start_cand,  # Global start index for this chunk
            query_meta_tensor=q_meta,
            cand_meta_tensor=cand_meta_chunk,
            chunk_size=4096,  # Internal inner-chunk batching
            threshold=distance_threshold,
        )

        if len(q_chunk_indices) > 0:
            # Indices are already on CPU from compute_batch_matches_radius
            all_q_out.append(q_chunk_indices)
            all_m_out.append(m_chunk_indices)
            all_d_out.append(dists_chunk)

        del cand_chunk
        del cand_meta_chunk
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    # Clear primary tensors
    del queries, q_indices, q_meta
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()

    if not all_q_out:
        return [], [], []

    return (
        torch.cat(all_q_out).numpy(),
        torch.cat(all_m_out).numpy(),
        torch.cat(all_d_out).numpy(),
    )

    candidate_data_cpu = (
        torch.from_numpy(candidate_data_cpu)
        if isinstance(candidate_data_cpu, np.ndarray)
        else candidate_data_cpu
    )
    candidate_meta_tensor = (
        torch.from_numpy(candidate_meta_tensor)
        if isinstance(candidate_meta_tensor, np.ndarray)
        else candidate_meta_tensor
    )

    all_q_out, all_m_out, all_d_out = [], [], []
    total_candidates = candidate_data_cpu.shape[0]

    for start_cand in range(0, total_candidates, max_cand_vram_chunk):
        end_cand = min(start_cand + max_cand_vram_chunk, total_candidates)
        cand_chunk = candidate_data_cpu[start_cand:end_cand].to(device)
        cand_meta_chunk = candidate_meta_tensor[start_cand:end_cand].to(device)

        q_chunk_indices, m_chunk_indices, dists_chunk = compute_batch_matches_radius(
            queries,
            cand_chunk,
            q_indices,
            start_cand,  # Global start index for this chunk
            query_meta_tensor=q_meta,
            cand_meta_tensor=cand_meta_chunk,
            chunk_size=4096,  # Internal inner-chunk batching
            threshold=distance_threshold,
        )

        if len(q_chunk_indices) > 0:
            q_rows = q_meta[q_chunk_indices - q_indices[0]]
            m_rows = cand_meta_chunk[m_chunk_indices - start_cand]

            same_sym = q_rows[:, 0] == m_rows[:, 0]
            time_diff = torch.abs(q_rows[:, 2] - m_rows[:, 2])
            max_window = torch.max(q_rows[:, 1], m_rows[:, 1])
            overlap = time_diff < (max_window // 2)

            exclude = same_sym & overlap
            valid = ~exclude

            all_q_out.append(q_chunk_indices[valid].cpu())
            all_m_out.append(m_chunk_indices[valid].cpu())
            all_d_out.append(dists_chunk[valid].cpu())

        del cand_chunk
        del cand_meta_chunk
        torch.cuda.empty_cache()

    if not all_q_out:
        return [], [], []

    return (
        torch.cat(all_q_out).numpy(),
        torch.cat(all_m_out).numpy(),
        torch.cat(all_d_out).numpy(),
    )


class AllSubsequencesDataset(Dataset):
    def __init__(self, all_subs=None, common_len=64, data_np=None, meta_list=None):
        self.common_len = common_len

        if data_np is not None and meta_list is not None:
            self.data_np = data_np
            self.meta = meta_list
            self.data = torch.from_numpy(self.data_np)
        else:
            if all_subs is None:
                raise ValueError("Must provide either all_subs OR data_np/meta_list")
            count = len(all_subs)
            self.data_np = np.empty((count, common_len), dtype=np.float32)
            self.meta = []
            for i, item in enumerate(all_subs):
                d = item["data"]
                if len(d) != common_len:
                    x_old = np.linspace(0, 1, len(d))
                    x_new = np.linspace(0, 1, common_len)
                    d = np.interp(x_new, x_old, d)
                self.data_np[i] = d
                self.meta.append(
                    (
                        item.get("symbol", "UNK"),
                        item.get("m", 0),
                        item.get("start_idx", 0),
                        item.get("start_date"),
                        item.get("end_date"),
                    )
                )
            self.data = torch.from_numpy(self.data_np)

        unique_syms = sorted(list(set(m[0] for m in self.meta)))
        sym_map = {s: i for i, s in enumerate(unique_syms)}
        tensor_meta_list = []
        for m in self.meta:
            sym_id = sym_map[m[0]]
            tensor_meta_list.append([sym_id, m[1], m[2]])
        self.meta_tensor = torch.tensor(tensor_meta_list, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], idx


class MotifEngine:
    def __init__(
        self,
        start_date: str = "2010-01-01",
        min_pattern_gains: float = 0.25,
        max_pattern_gains: float = 3.0,
        break_out_gains: float = 0.25,
        stock_limit: int | None = 5000,
        windows=[30, 45, 60, 75, 90],
        motif_file: str | None = None,
        process_date: str | None = None,
        lookback: int = 20,
        min_match_count: int = 4,
        distance_threshold: float = 0.32,
        # Phase 1 refresh controls
        refresh_phase1: bool = False,
        fresh_daily: bool = False,
        validate_mode: bool = True,
        dev_mode: bool = False,
    ):
        self.start_date = start_date
        self.min_pattern_gains = min_pattern_gains
        self.max_pattern_gains = max_pattern_gains
        self.break_out_gains = break_out_gains
        self.stock_limit = stock_limit
        self.windows = windows
        self.motif_file = motif_file
        self.process_date = process_date
        self.lookback = lookback
        self.min_match_count = min_match_count
        self.distance_threshold = distance_threshold
        self.validate_mode = validate_mode
        self.dev_mode = dev_mode

        # Phase 1 refresh controls
        self.refresh_phase1 = bool(refresh_phase1)
        self.fresh_daily = bool(fresh_daily)

        self.tracker = JobTracker(None, "motif_pattern_recognition")
        if self.process_date and not motif_file:
            self.motif_file = "motifs.pkl"
        else:
            self.motif_file = motif_file

        self.motifs = None
        load_dotenv(
            dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
        )
        self.db_schema = (
            "dev" if self.dev_mode else os.environ.get("DB_SCHEMA", "stock")
        )
        self._conn_string = f"postgresql://{os.environ.get('DB_USER')}:{os.environ.get('DB_PASSWORD')}@{os.environ.get('DB_HOST')}/{os.environ.get('DB_NAME', 'stock')}"
        self._engine = create_engine(
            self._conn_string,
            connect_args={"options": f"-c search_path={self.db_schema},stock,public"},
            pool_size=5,
            max_overflow=10,
        )

    def run_scan(self):
        self.tracker.start()
        try:
            # Optional Phase 1 refresh behavior
            # - refresh_phase1: always rebuild Phase 1 library
            # - fresh_daily: rebuild Phase 1 library only if motifs.pkl wasn't updated today
            motif_path_for_refresh = self.motif_file or "motifs.pkl"
            force_discovery = bool(self.refresh_phase1)
            if self.fresh_daily:
                try:
                    if not os.path.exists(motif_path_for_refresh):
                        force_discovery = True
                    else:
                        mtime = dt.fromtimestamp(
                            os.path.getmtime(motif_path_for_refresh)
                        )
                        if mtime.date() != dt.now().date():
                            force_discovery = True
                except Exception:
                    # On any stat error, fall back to safe behavior: rebuild
                    force_discovery = True

            if force_discovery:
                print(
                    f">>> Phase 1 refresh enabled: rebuilding motif library (fresh_daily={self.fresh_daily}, refresh_phase1={self.refresh_phase1})"
                )
                # Treat as a fresh run to trigger cleanup + rebuild
                self.motif_file = None

            is_fresh_run = self.motif_file is None
            if is_fresh_run:
                print(">>> Fresh Run Detected: Cleaning up old motif files...")
                for f in ["motifs.pkl", "motifs_validated.pkl"]:
                    if os.path.exists(f):
                        os.remove(f)

            has_motif_file = self.motif_file and os.path.exists(self.motif_file)
            run_discovery = is_fresh_run or not has_motif_file

            if run_discovery:
                print(
                    "\n"
                    + "═" * 80
                    + "\n PHASE 1: DISCOVERY (Finding Candidate Motifs)\n"
                    + "═" * 80
                    + "\n"
                )
                wants_validation = self.validate_mode
                self.validate_mode = False
                self.init_db()
                self.symbols = self.get_large_cap_symbols()
                self.run_distributed_motif_search()
                self.validate_mode = wants_validation
                self.motif_file = "motifs.pkl"
                if not self.validate_mode:
                    results = self.process_motifs(current_window=self.lookback)
                    self.tracker.finish(success=True)
                    return results

            if self.validate_mode:
                # PHASE 2 — BACKWARD-ONLY MATCHING (no look-ahead bias)
                # For each query pattern (symbol_a), we only match against
                # historical patterns (symbol_b) that COMPLETED BEFORE the
                # query pattern started. This mirrors real-time trading: you
                # can only reference patterns you've already observed. The
                # temporal filter is enforced in the GPU match loop via:
                #   end_date_b < start_date_a
                print(
                    "\n"
                    + "═" * 80
                    + "\n PHASE 2: VALIDATION (Calculating True Win Rate — Backward-Only Matching)\n"
                    + "═" * 80
                    + "\n"
                )
                if not hasattr(self, "symbols") or not self.symbols:
                    self.init_db()
                    self.symbols = self.get_large_cap_symbols()
                self.run_distributed_motif_search()
                results = self.process_motifs(
                    process_date=self.process_date, current_window=self.lookback
                )
                self.tracker.finish(success=True)
                return results

            if has_motif_file and not self.validate_mode:
                print(f"Simulation Mode: Loading {self.motif_file}...")
                self.load_motifs(self.motif_file)
                results = self.process_motifs(
                    process_date=self.process_date, current_window=self.lookback
                )
                self.tracker.finish(success=True)
                return results

        except Exception as e:
            logger.error(f"Scan failed: {e}")
            self.tracker.finish(success=False)
            raise

    def init_db(self):
        print(f"Ensuring database tables exist in schema '{self.db_schema}'...")
        with self._engine.begin() as conn:
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {self.db_schema}"))
            conn.execute(
                text("""
                CREATE TABLE IF NOT EXISTS explosive_motifs (
                    id BIGSERIAL PRIMARY KEY, symbol_a TEXT NOT NULL, window_a_days INTEGER NOT NULL, start_date_a DATE NOT NULL, end_date_a DATE NOT NULL,
                    symbol_b TEXT NOT NULL, window_b_days INTEGER NOT NULL, start_date_b DATE NOT NULL, end_date_b DATE NOT NULL, dtw_distance FLOAT NOT NULL,
                    future_30d_gain_a FLOAT NOT NULL, future_30d_gain_b FLOAT NOT NULL, discovered_at TIMESTAMP, pattern_a_id TEXT, pattern_b_id TEXT,
                    CONSTRAINT unique_pair UNIQUE(symbol_a, start_date_a, symbol_b, start_date_b)
                );
                CREATE INDEX IF NOT EXISTS idx_explosive_motifs_end_date_a_gain_b ON explosive_motifs (end_date_a, future_30d_gain_b);
                CREATE INDEX IF NOT EXISTS idx_explosive_motifs_end_date_b_gain_a ON explosive_motifs (end_date_b, future_30d_gain_a);
            """)
            )
        print("Database ready.")

    def get_large_cap_symbols(self):
        query = f"SELECT symbol, market_cap FROM stock.symbols_info WHERE market_cap > 300000000 AND quote_type = 'EQUITY' ORDER BY market_cap DESC LIMIT {self.stock_limit}"
        try:
            with self._engine.connect() as conn:
                df = pd.read_sql(query, conn)
            return df["symbol"].tolist()
        except Exception as e:
            print(f"Error fetching symbols: {e}")
            return []

    def run_distributed_motif_search(self):
        engine = self._engine
        query_numpy, query_meta_numpy, query_ds = None, None, None

        if self.validate_mode:
            print(
                f"\nVALIDATION MODE ENABLED: Loading motifs from {self.motif_file} as QUERIES..."
            )
            # In validation, we search the library against EVERYTHING in history
            self.min_pattern_gains = -1.0
            with open(self.motif_file, "rb") as f:
                raw_motifs = pickle.load(f)
            query_subs, seen_queries = [], set()
            for m in raw_motifs:
                sym, start = m["symbol_a"], m["start_date_a"]
                real_start_idx = m["query_meta"][2] if "query_meta" in m else 0
                win = m["window_a_days"] if "window_a_days" in m else m["window_a"]
                if (sym, start, win) in seen_queries:
                    continue
                seen_queries.add((sym, start, win))
                query_subs.append(
                    {
                        "data": np.array(m["normalized_subseq_a"], dtype=np.float32),
                        "symbol": sym,
                        "m": win,
                        "start_idx": real_start_idx,
                        "start_date": start,
                        "end_date": m["end_date_a"],
                    }
                )
            print(
                f"   Deduplication: Reduced {len(raw_motifs):,} to {len(query_subs):,} patterns."
            )
            query_ds = AllSubsequencesDataset(query_subs, common_len=64)
            query_numpy, query_meta_numpy = (
                query_ds.data_np,
                query_ds.meta_tensor.numpy(),
            )
        else:
            # In Discovery, we only want to find high-performers to build our library
            if self.min_pattern_gains < 0:
                self.min_pattern_gains = 0.25

        # ——————————————————————————————————————————————————————————————————————
        # 2. BATCHED MARKET SEARCH (Prevents System RAM OOM)
        # ——————————————————————————————————————————————————————————————————————
        symbols_to_process = self.symbols

        # DYNAMIC BATCHING:
        # Discovery: Use large batches (or all) because only 'Winners' are loaded (~1.2M records)
        # Validation: Use small batches because 'Everything' is loaded (~38M records)
        stock_batch_size = 600 if self.validate_mode else 5000

        first_flush, all_symbols_results = True, []
        symbol_batches = [
            symbols_to_process[i : i + stock_batch_size]
            for i in range(0, len(symbols_to_process), stock_batch_size)
        ]

        if not self.validate_mode:
            print(
                f"Starting Discovery (Global Search: {len(symbols_to_process)} stocks)..."
            )
        else:
            print(
                f"Starting Batched Validation ({len(symbol_batches)} market chunks)..."
            )

        for batch_idx, current_symbols in enumerate(symbol_batches):
            if self.validate_mode:
                print(
                    f"\n>>> PROCESSING MARKET CHUNK {batch_idx + 1}/{len(symbol_batches)} ({len(current_symbols)} stocks)"
                )

            # 2a. BULK Fetch Prices for this batch (One query instead of 600)
            prices_dict = {}
            try:
                sym_list = "', '".join(current_symbols)
                sql = f"SELECT symbol, date, adj_close as close FROM stock.prices_daily WHERE symbol IN ('{sym_list}') AND date >= '{self.start_date}' ORDER BY symbol, date"
                with engine.connect() as conn:
                    df_chunk = pd.read_sql(sql, conn)
                    for sym, df_sym in df_chunk.groupby("symbol"):
                        if len(df_sym) >= 300:
                            prices_dict[sym] = (
                                df_sym["close"].values.astype(np.float64).tolist(),
                                df_sym["date"].values.tolist(),
                            )
                del df_chunk
            except Exception as e:
                logger.error(f"Bulk fetch error: {e}")

            if not prices_dict:
                continue

            def stream_local(p_dict):
                with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
                    futures = {
                        ex.submit(
                            extract_strong_moves_only,
                            sym,
                            p_dict[sym][0],
                            p_dict[sym][1],
                            self.windows,
                            self.min_pattern_gains,
                            self.max_pattern_gains,
                        ): sym
                        for sym in p_dict
                    }
                    for f in as_completed(futures):
                        res = f.result()
                        if res:
                            yield res

            data_list, meta_list, sub_cache = [], [], {}
            for stock_subs in stream_local(prices_dict):
                for s in stock_subs:
                    sub_cache[(s["symbol"], s["start_idx"], s["m"])] = s.get(
                        "future_30d_gain"
                    )
                meta_list.extend(
                    [
                        (
                            s["symbol"],
                            s["m"],
                            s["start_idx"],
                            s.get("start_date"),
                            s.get("end_date"),
                        )
                        for s in stock_subs
                    ]
                )
                data_list.append(np.stack([s["data"] for s in stock_subs]))

            if not data_list:
                continue
            data_numpy = np.concatenate(data_list)
            dataset = AllSubsequencesDataset(data_np=data_numpy, meta_list=meta_list)
            meta_tensor_numpy = dataset.meta_tensor.numpy()

            if self.validate_mode:
                # GPU Optimization: Increased batch size from 500 to 10,000
                # to saturate Tensor Cores on 8GB+ GPUs
                queries_source, queries_meta, search_batch_size = (
                    query_numpy,
                    query_meta_numpy,
                    10000,
                )
            else:
                queries_source, queries_meta = data_numpy, meta_tensor_numpy
                search_batch_size = 5000

            def flush_local(results_list):
                nonlocal first_flush
                if not results_list:
                    return
                df = pd.DataFrame(results_list)
                if "distance" in df.columns:
                    df.rename(columns={"distance": "dtw_distance"}, inplace=True)
                # Save ALL matches — no future gain filtering (removes look-ahead bias)
                df_save = df.copy()
                if df_save.empty:
                    return
                df_save = df_save[
                    ~(
                        (df_save["symbol_a"] == df_save["symbol_b"])
                        & (df_save["start_date_a"] == df_save["start_date_b"])
                    )
                ]
                df_save["discovered_at"] = dt.now(pytz.timezone("US/Central")).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                df_save.rename(
                    columns={"window_a": "window_a_days", "window_b": "window_b_days"},
                    inplace=True,
                )
                df_save = df_save.sort_values(
                    "dtw_distance", ascending=True
                ).drop_duplicates(
                    subset=["symbol_a", "start_date_a", "symbol_b", "start_date_b"]
                )
                df_db = df_save.drop(
                    columns=[
                        "query_meta",
                        "match_meta",
                        "pair_sig",
                        "normalized_subseq_a",
                        "normalized_subseq_b",
                        "days_a_old",
                        "days_b_old",
                        "is_live_a",
                        "is_live_b",
                    ],
                    errors="ignore",
                )
                loading_table = "explosive_motifs_loading"
                if first_flush:
                    with engine.begin() as conn:
                        conn.execute(
                            text(
                                f"CREATE TABLE IF NOT EXISTS {loading_table} (LIKE explosive_motifs INCLUDING ALL)"
                            )
                        )
                        conn.execute(text(f"TRUNCATE TABLE {loading_table}"))
                    first_flush = False
                self.fast_to_sql(df_db, loading_table)

            batch_ranges = [
                (i, min(i + search_batch_size, len(queries_source)))
                for i in range(0, len(queries_source), search_batch_size)
            ]
            chunk_results = []
            with self.tracker.get_tqdm(
                total=len(batch_ranges), desc=f"GPU (Chunk {batch_idx + 1})"
            ) as pbar:
                for i, (start, end) in enumerate(batch_ranges):
                    q_out_idxs, m_out_idxs, d_vals = process_batch_gpu(
                        queries_source[start:end],
                        np.arange(start, end),
                        data_numpy,
                        meta_tensor_numpy,
                        query_meta_tensor=queries_meta[start:end],
                        distance_threshold=self.distance_threshold,
                    )
                    for k in range(len(q_out_idxs)):
                        q_idx, m_idx, d = (
                            int(q_out_idxs[k]),
                            int(m_out_idxs[k]),
                            float(d_vals[k]),
                        )
                        qm, mm = (
                            (
                                query_ds.meta[q_idx]
                                if self.validate_mode
                                else dataset.meta[q_idx]
                            ),
                            dataset.meta[m_idx],
                        )
                        # BACKTEST INTEGRITY: Enforce temporal ordering so matches
                        # only reference patterns that have already fully played out.
                        # In real-time trading, when you observe query pattern A, you
                        # can only compare it against historical patterns (B) that
                        # completed before A began. Allowing future matches would be
                        # look-ahead bias — inflating win rates with trades you could
                        # never have taken.
                        #   mm[4] = end_date_b   (when the match pattern completed)
                        #   qm[3] = start_date_a (when the query pattern began)
                        if self.validate_mode and str(mm[4]) >= str(qm[3]):
                            continue
                        res = {
                            "distance": d,
                            "query_meta": qm,
                            "match_meta": mm,
                            "symbol_a": qm[0],
                            "symbol_b": mm[0],
                            "future_30d_gain_a": 0.0,
                            "future_30d_gain_b": float(
                                sub_cache.get((mm[0], mm[2], mm[1]), 0.0)
                            ),
                            "start_date_a": qm[3],
                            "end_date_a": qm[4],
                            "start_date_b": mm[3],
                            "end_date_b": mm[4],
                            "window_a": qm[1],
                            "window_b": mm[1],
                        }
                        if not self.validate_mode:
                            (
                                res["normalized_subseq_a"],
                                res["normalized_subseq_b"],
                                res["future_30d_gain_a"],
                            ) = (
                                data_numpy[q_idx].tolist(),
                                data_numpy[m_idx].tolist(),
                                float(sub_cache.get((qm[0], qm[2], qm[1]), 1.0)),
                            )
                        chunk_results.append(res)
                    pbar.update(1)
                    if self.validate_mode and (i + 1) % 5 == 0:
                        flush_local(chunk_results)
                        chunk_results = []
            if self.validate_mode:
                flush_local(chunk_results)
            else:
                all_symbols_results.extend(chunk_results)
            del dataset, data_numpy, sub_cache, meta_list
            gc.collect()
            torch.cuda.empty_cache()

        if self.validate_mode:
            if not first_flush:
                print("\n   Performing atomic table swap...")
                with engine.begin() as conn:
                    conn.execute(text("TRUNCATE TABLE explosive_motifs"))
                    conn.execute(
                        text(
                            "INSERT INTO explosive_motifs SELECT * FROM explosive_motifs_loading"
                        )
                    )
                    conn.execute(text("DROP TABLE explosive_motifs_loading"))
                print("   Database updated.")
            return []
        else:
            self.motifs = all_symbols_results
            self.save_motifs("motifs.pkl")
            return self.motifs

    def fast_to_sql(self, df, table_name):
        raw_conn = self._engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                # Use pid and random int to ensure uniqueness even if called multiple times per second
                temp_suffix = (
                    f"{int(time.time())}_{os.getpid()}_{np.random.randint(100000)}"
                )
                temp_table = f"temp_{table_name}_{temp_suffix}"
                cur.execute(
                    f"CREATE TEMP TABLE {temp_table} (LIKE {table_name} INCLUDING ALL)"
                )
                cur.execute(
                    f"ALTER TABLE {temp_table} DROP CONSTRAINT IF EXISTS {temp_table}_pkey"
                )
                output = io.StringIO()
                df.to_csv(output, sep="\t", header=False, index=False)
                output.seek(0)
                cols = ", ".join([f'"{c}"' for c in df.columns])
                sql = f"COPY {temp_table} ({cols}) FROM STDIN WITH (FORMAT CSV, DELIMITER '\t', NULL '')"
                cur.copy_expert(sql, output)
                cur.execute(
                    f"INSERT INTO {table_name} ({cols}) SELECT {cols} FROM {temp_table} ON CONFLICT (symbol_a, start_date_a, symbol_b, start_date_b) DO NOTHING"
                )
            raw_conn.commit()
        except Exception as e:
            print(f"Error in fast_to_sql: {e}")
            logger.error(f"Error in fast_to_sql: {e}")
            raw_conn.rollback()
            raise
        finally:
            raw_conn.close()

    def save_motifs(self, filepath: str):
        if not self.motifs:
            return
        with open(filepath, "wb") as f:
            pickle.dump(self.motifs, f)

    def load_motifs(self, filepath: str):
        with open(filepath, "rb") as f:
            self.motifs = pickle.load(f)

    def process_motifs(self, current_window: int = 10, process_date: str | None = None):
        if self.motifs:
            df = pd.DataFrame(self.motifs)
            if "distance" in df.columns:
                df.rename(columns={"distance": "dtw_distance"}, inplace=True)
            df = df[df["dtw_distance"] <= self.distance_threshold].copy()
            df["end_date_a"], df["end_date_b"] = (
                pd.to_datetime(df["end_date_a"]),
                pd.to_datetime(df["end_date_b"]),
            )
            # Save ALL matches — no future gain filtering (removes look-ahead bias)
            df_save = df.copy()
            df_save["discovered_at"] = dt.now(pytz.timezone("US/Central")).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            df_save.rename(
                columns={"window_a": "window_a_days", "window_b": "window_b_days"},
                inplace=True,
            )
            df_save = df_save.sort_values(
                "dtw_distance", ascending=True
            ).drop_duplicates(
                subset=["symbol_a", "start_date_a", "symbol_b", "start_date_b"]
            )
            df_db = df_save.drop(
                columns=[
                    "query_meta",
                    "match_meta",
                    "pair_sig",
                    "normalized_subseq_a",
                    "normalized_subseq_b",
                    "days_a_old",
                    "days_b_old",
                    "is_live_a",
                    "is_live_b",
                ],
                errors="ignore",
            )
            if process_date is None:
                self.fast_to_sql(df_db, "explosive_motifs")

        print(
            "\n"
            + "═" * 80
            + "\n QUALIFIED MOTIF REPORT (Win Rate > 50%, Avg Return > 5%)\n"
            + "═" * 80
        )
        report_query = f"""
            SELECT symbol_a as symbol, start_date_a as date, window_a_days as window,
                count(*) as total_matches,
                count(CASE WHEN future_30d_gain_b != 0 THEN 1 END) as known_outcomes,
                avg(future_30d_gain_b) * 100 as avg_return_pct,
                (count(CASE WHEN future_30d_gain_b >= {self.break_out_gains} THEN 1 END)::float
                 / NULLIF(count(CASE WHEN future_30d_gain_b != 0 THEN 1 END), 0)) * 100 as win_rate_pct
            FROM explosive_motifs
            WHERE future_30d_gain_b != 0
            GROUP BY 1, 2, 3
            HAVING count(CASE WHEN future_30d_gain_b != 0 THEN 1 END) >= 3
            ORDER BY win_rate_pct DESC, avg_return_pct DESC LIMIT 50;
        """
        try:
            df_qual = pd.read_sql(report_query, self._engine)
            for _, row in df_qual.iterrows():
                print(
                    f"   {row.symbol:8} ({row.date}) | Window: {row.window:3}d | Matches: {int(row.known_outcomes):3} | Win Rate: {row.win_rate_pct:5.1f}% | Avg Return: +{row.avg_return_pct:5.1f}%"
                )
            if df_qual.empty:
                print("   No qualified motifs found.")
        except Exception as e:
            print(f"   Error: {e}")

        target_date = (
            pd.to_datetime(process_date).date()
            if process_date
            else pd.Timestamp.now().date()
        )
        print(
            "\n"
            + "═" * 80
            + f"\n LIVE BREAKOUTS DETECTED (As of {target_date})\n"
            + "═" * 80
        )
        try:
            df_live = pd.read_sql(
                f"SELECT * FROM stock.get_live_breakouts('{target_date}'::date, {self.lookback}, {self.break_out_gains}, {self.min_match_count})",
                self._engine,
            )
            for _, row in df_live.sort_values(
                "match_count", ascending=False
            ).iterrows():
                print(
                    f"   {row.symbol:8} → {row.match_count:3} matches | Avg Return: +{row.avg_return_pct:5.1f}% | Best Match: {row.best_historical_match:6} | ended {row.days_since_pattern_end}d ago"
                )
            if df_live.empty:
                print("   No live breakouts.")
        except Exception:
            pass
        print("═" * 80 + "\n")


def print_banner():
    D, G, C, RESET = "\033[90m", "\033[92m", "\033[96m", "\033[0m"
    print(
        f"\033[38;5;34m\n    ██████╗  █████╗ ████████╗████████╗███████╗██████╗ ███╗   ██╗\n    ██╔══██╗██╔══██╗╚══██╔══╝╚══██╔══╝██╔════╝██╔══██╗████╗  ██║\n    ██████╔╝███████║   ██║      ██║   █████╗  ██████╔╝██╔██╗ ██║\n    ██╔═══╝ ██╔══██║   ██║      ██║   ██╔══╝  ██╔══██╗██║╚██╗██║\n    ██║     ██║  ██║   ██║      ██║   ███████╗██║  ██║██║ ╚████║\n    ╚═╝     ╚═╝  ╚═╝   ╚═╝      ╚═╝   ╚══════╝╚═╝  ╚═╝╚═╝  ╚═══╝\n    ██╗  ██╗██╗   ██╗███╗   ██╗████████╗███████╗██████╗\n    ██║  ██║██║   ██║████╗  ██║╚══██╔══╝██╔════╝██╔══██╗\n    ███████║██║   ██║██╔██╗ ██║   ██║   █████╗  ██████╔╝\n    ██╔══██║██║   ██║██║╚██╗██║   ██║   ██╔══╝  ██╔══██╗\n    ██║  ██║╚██████╔╝██║ ╚████║   ██║   ███████╗██║  ██║\n    ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═══╝   ╚═╝   ╚══════╝╚═╝  ╚═╝{RESET}\n"
    )
    print(
        f"    {D}QUANTITATIVE SURVEILLANCE ENGINE v2.0{RESET}\n    {D}-------------------------------------{RESET}"
    )
    print(f"    SYSTEM: {G}ONLINE{RESET}  |  TARGET: {C}EXPLOSIVE BREAKOUTS{RESET}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Motif Pattern Recognition Engine")
    parser.add_argument("--start_date", type=str, default="2010-01-01")
    parser.add_argument("--min_pattern_gains", type=float, default=0.25)
    parser.add_argument("--max_pattern_gains", type=float, default=3.0)
    parser.add_argument("--break_out_gains", type=float, default=0.25)
    parser.add_argument("--stock_limit", type=int, default=5000)
    parser.add_argument("--windows", nargs="+", type=int, default=[30, 45, 60, 75, 90])
    parser.add_argument("--motif_file", type=str, default=None)
    parser.add_argument("--process_date", type=str, default=None)
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument(
        "--refresh_phase1",
        action="store_true",
        default=False,
        help="Force a Phase 1 rebuild (recreate motifs.pkl) before Phase 2.",
    )
    parser.add_argument(
        "--fresh_daily",
        action="store_true",
        default=False,
        help="Rebuild Phase 1 only if motifs.pkl wasn't updated today.",
    )
    parser.add_argument("--min_match_count", type=int, default=4)
    parser.add_argument("--distance_threshold", type=float, default=0.32)
    parser.add_argument(
        "--include_banner", action="store_true", dest="include_banner", default=True
    )
    parser.add_argument("--validate", action="store_true", default=True)
    parser.add_argument("--no-validate", action="store_false", dest="validate")
    parser.add_argument("--dev", action="store_true", default=False)

    args = parser.parse_args()
    if args.include_banner:
        print_banner()
    engine = MotifEngine(
        start_date=args.start_date,
        min_pattern_gains=args.min_pattern_gains,
        max_pattern_gains=args.max_pattern_gains,
        break_out_gains=args.break_out_gains,
        stock_limit=args.stock_limit,
        windows=args.windows,
        motif_file=args.motif_file,
        process_date=args.process_date,
        lookback=args.lookback,
        min_match_count=args.min_match_count,
        distance_threshold=args.distance_threshold,
        validate_mode=args.validate,
        dev_mode=args.dev,
    )

    # Phase 1 refresh flags
    engine.refresh_phase1 = bool(args.refresh_phase1)
    engine.fresh_daily = bool(args.fresh_daily)

    engine.run_scan()
