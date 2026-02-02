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
    # Use log-price for shape matching (e.g., Head & Shoulders patterns).
    # Log-price preserves geometric shapes better than log-returns, which are noisy around zero.
    # Z-normalization handles scale invariance.

    log_price = safe_log_prices(price_series)
    data_tensor = torch.from_numpy(log_price).float()

    subsequences = []

    for m in windows:
        if len(data_tensor) < m:
            continue

        # Unfold to get windows
        # shape (L, m)
        subs = data_tensor.unfold(0, m, 1)

        # Convert to numpy for easier handling if needed, or keep torch
        subs_np = subs.numpy()

        # Detrend to remove linear trends before Z-normalization
        subs_detrended = np.array([detrend(sub) for sub in subs_np])

        # Z-normalize each window
        subs_norm = z_normalize(subs_detrended)

        for i in range(len(subs_norm)):
            raw_sub = subs_norm[i]

            if common_len:
                # Resample to common length
                final_sub = resample_series(raw_sub, common_len)
                # DO NOT Z-NORMALIZE AGAIN!
                # Just ensure no NaN/infinite
                if not np.isfinite(final_sub).all():
                    continue
            else:
                final_sub = raw_sub

            final_sub = final_sub.astype(np.float32)

            sub = {
                "m": m,
                "start_idx": i,
                "data": final_sub.astype(np.float32),  # ← numpy array, not list
                "original_len": m,
            }
            if dates is not None:
                sub["start_date"] = str(dates[i])
                sub["end_date"] = str(dates[i + m - 1])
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

        # We check if we have enough future data to calculate the gain
        # We need indices up to: end_idx + gain_days
        # returns array has valid indices 0 to total_len-1

        if end_idx + gain_days < total_len:
            # HISTORICAL: We have enough data to verify the outcome
            future_ret = np.sum(returns[end_idx + 1 : end_idx + gain_days + 1])
            gain = np.exp(future_ret) - 1

            if min_pattern_gains <= gain <= max_pattern_gains:
                sub["future_30d_gain"] = gain
                strong_subs.append(sub)
        else:
            # LIVE/RECENT: Not enough data to verify outcome yet
            # Keep it as a candidate query
            sub["future_30d_gain"] = 0.0
            strong_subs.append(sub)

    return strong_subs


def extract_strong_moves_only(
    symbol: str, prices_list, dates_list, windows, min_pattern_gains, max_pattern_gains
):
    prices = np.array(prices_list, dtype=np.float64)
    dates = np.array(dates_list)

    subs = extract_subsequences(prices, windows, common_len=100, dates=dates)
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

    # Prepare query meta info once
    q_sym, q_len, q_start = None, None, None
    if query_meta_tensor is not None:
        # query_indices is on GPU, meta_tensor is on CPU.
        # We need to index meta_tensor with CPU indices.
        # The `batch_indices` passed to find_motifs are from the dataloader and are on CPU.
        # Let's assume query_indices is passed on CPU.
        q_meta = query_meta_tensor[query_indices.cpu()].to(device)
        q_sym = q_meta[:, 0].unsqueeze(1)
        q_len = q_meta[:, 1].unsqueeze(1)
        q_start = q_meta[:, 2].unsqueeze(1)

    for i in range(0, N, chunk_size):
        cand_chunk = candidate_batch[i : i + chunk_size].to(device)

        with autocast(device_type="cuda"):
            dots = torch.matmul(query_batch, cand_chunk.T)
            # Normalized z-score distance (0–2.0 range, standard in literature)
            dists = torch.sqrt(2.0 * (1.0 - dots / L))

        dists = dists.to(torch.float32)

        # Mask self-matches (Exact Index)
        start_val = cand_indices_start + i
        c_idx = torch.arange(
            start_val, start_val + cand_chunk.shape[0], device=device
        ).unsqueeze(0)
        q_idx_global = query_indices.unsqueeze(1)
        mask = q_idx_global == c_idx
        dists[mask] = float("inf")

        # Mask Trivial Matches (Exclusion Zone)
        if q_sym is not None and cand_meta_tensor is not None:
            c_chunk_meta = cand_meta_tensor[
                start_val : start_val + cand_chunk.shape[0]
            ].to(device)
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
    chunk_size=4096,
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

    # Prepare query meta info once
    q_sym, q_len, q_start = None, None, None
    if query_meta_tensor is not None:
        # Note: query_meta_tensor should already be on GPU and align with query_batch
        # query_indices are global. We need relative indices to index q_meta if it's just the batch.
        # However, if we pass the FULL meta tensor, we index with global.
        # Let's assume we index relative to the batch start.
        q_rel_indices = query_indices - query_indices[0]
        q_rows = query_meta_tensor[q_rel_indices]
        q_sym = q_rows[:, 0].unsqueeze(1)
        q_len = q_rows[:, 1].unsqueeze(1)
        q_start = q_rows[:, 2].unsqueeze(1)

    for i in range(0, N, chunk_size):
        # candidate_batch is already a GPU chunk
        cand_chunk = candidate_batch[i : i + chunk_size]

        with autocast(device_type="cuda"):
            dots = torch.matmul(query_batch, cand_chunk.T)
            # Normalized z-score distance
            dists = torch.sqrt(2.0 * torch.clamp(1.0 - dots / L, min=0.0))

        dists = dists.to(torch.float32)

        # Mask self-matches (Exact Index)
        start_val = cand_indices_start + i
        c_idx = torch.arange(
            start_val, start_val + cand_chunk.shape[0], device=device
        ).unsqueeze(0)
        q_idx_global = query_indices.unsqueeze(1)
        mask = q_idx_global == c_idx
        dists[mask] = float("inf")

        # Mask Trivial Matches (Exclusion Zone)
        if q_sym is not None and cand_meta_tensor is not None:
            # cand_meta_tensor is already a GPU chunk
            c_chunk_meta = cand_meta_tensor[i : i + cand_chunk.shape[0]]
            c_sym = c_chunk_meta[:, 0].unsqueeze(0)
            c_start = c_chunk_meta[:, 2].unsqueeze(0)

            same_sym = q_sym == c_sym
            time_diff = torch.abs(q_start - c_start)
            overlap = time_diff < (q_len // 2)

            exclusion_mask = same_sym & overlap
            dists[exclusion_mask] = float("inf")

        # Find matches within radius
        valid_mask = dists < threshold
        matches_indices = valid_mask.nonzero()  # [N_matches, 2]

        if matches_indices.shape[0] > 0:
            q_local = matches_indices[:, 0]
            c_local = matches_indices[:, 1]

            batch_dists = dists[q_local, c_local]

            # Global indices
            q_global = query_indices[q_local]
            c_global = cand_indices_start + i + c_local

            all_q_indices.append(q_global)
            all_m_indices.append(c_global)
            all_dists.append(batch_dists)

    # Concatenate results
    if not all_q_indices:
        return (
            torch.tensor([], device=device, dtype=torch.long),
            torch.tensor([], device=device, dtype=torch.long),
            torch.tensor([], device=device, dtype=torch.float32),
        )

    return (
        torch.cat(all_q_indices),
        torch.cat(all_m_indices),
        torch.cat(all_dists),
    )


def process_batch_gpu(
    query_batch_cpu,
    query_indices,
    candidate_data_cpu,
    candidate_meta_tensor,
    query_meta_tensor=None,
    distance_threshold=0.35,
    max_cand_vram_chunk=2000000, # Approx 800MB per chunk for 100-len float32
):
    """
    Standalone function to process a batch on GPU.
    Optimized for massive candidate sets that exceed VRAM.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Move queries to GPU
    queries = torch.tensor(query_batch_cpu, device=device)
    q_indices = torch.tensor(query_indices, device=device)
    
    # Move Query Meta to GPU (This should be the meta for the batch ONLY)
    q_meta = torch.tensor(query_meta_tensor, device=device)

    candidate_data_cpu = torch.from_numpy(candidate_data_cpu) if isinstance(candidate_data_cpu, np.ndarray) else candidate_data_cpu
    candidate_meta_tensor = torch.from_numpy(candidate_meta_tensor) if isinstance(candidate_meta_tensor, np.ndarray) else candidate_meta_tensor

    all_q_out = []
    all_m_out = []
    all_d_out = []

    total_candidates = candidate_data_cpu.shape[0]

    # ——————————————————————————————————————————————————————————————————————
    # CHUNKED CANDIDATE SEARCH (Fits 38M candidates into 8GB VRAM)
    # ——————————————————————————————————————————————————————————————————————
    for start_cand in range(0, total_candidates, max_cand_vram_chunk):
        end_cand = min(start_cand + max_cand_vram_chunk, total_candidates)
        
        # Load only this chunk of candidates into VRAM
        cand_chunk = candidate_data_cpu[start_cand:end_cand].to(device)
        cand_meta_chunk = candidate_meta_tensor[start_cand:end_cand].to(device)

        # Radius search for matches in this chunk
        q_chunk_indices, m_chunk_indices, dists_chunk = compute_batch_matches_radius(
            queries,
            cand_chunk,
            q_indices,
            start_cand, # Global start index for this chunk
            query_meta_tensor=q_meta,
            cand_meta_tensor=cand_meta_chunk,
            chunk_size=4096, # Internal inner-chunk batching
            threshold=distance_threshold,
        )

        # Filter trivial matches (Inside the chunk)
        if len(q_chunk_indices) > 0:
            # Indexing relative to the query batch
            q_rows = q_meta[q_chunk_indices - q_indices[0]]
            # Indexing relative to the candidate chunk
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

        # Cleanup chunk to free VRAM for next iteration
        del cand_chunk
        del cand_meta_chunk
        torch.cuda.empty_cache()

    if not all_q_out:
        return [], [], []

    return torch.cat(all_q_out).numpy(), torch.cat(all_m_out).numpy(), torch.cat(all_d_out).numpy()


class AllSubsequencesDataset(Dataset):
    def __init__(self, all_subs=None, common_len=100, data_np=None, meta_list=None):
        self.common_len = common_len

        if data_np is not None and meta_list is not None:
            # OPTIMIZED PATH: Pre-computed arrays provided
            self.data_np = data_np
            self.meta = meta_list
            self.data = torch.from_numpy(self.data_np)
        else:
            # LEGACY PATH: List of dicts provided (High Memory)
            # all_subs is a list of dicts with 'data' (numpy array)
            if all_subs is None:
                raise ValueError("Must provide either all_subs OR data_np/meta_list")
                
            count = len(all_subs)
            self.data_np = np.empty((count, common_len), dtype=np.float32)
            self.meta = []

            for i, item in enumerate(all_subs):
                d = item["data"]
                # Ensure it is common_len
                if len(d) != common_len:
                    # Resample if not already done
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

        # Create meta tensors for GPU masking
        # Map symbols to integers
        unique_syms = sorted(list(set(m[0] for m in self.meta)))
        sym_map = {s: i for i, s in enumerate(unique_syms)}

        tensor_meta_list = []
        for m in self.meta:
            sym_id = sym_map[m[0]]
            # m[1] is window length, m[2] is start_idx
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
        min_pattern_gains: float = 0.4,
        max_pattern_gains: float = 3.0,
        break_out_gains: float = 0.4,
        stock_limit: int | None = 5000,
        windows=[30, 45, 60, 75, 90, 120],
        motif_file: str | None = None,
        process_date: str | None = None,
        lookback: int = 20,
        min_match_count: int = 5,
        distance_threshold: float = 0.31,
        validate_mode: bool = False,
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

        self.tracker = JobTracker(None, "motif_pattern_recognition")

        # Auto-default motif_file if running a simulation for a specific date
        if self.process_date and not motif_file:
            self.motif_file = "motifs.pkl"
        else:
            self.motif_file = motif_file

        self.motifs: List | None = None
        self.current_patterns: pd.DataFrame | None = None
        self.historical_patterns: pd.DataFrame | None = None

        load_dotenv(
            dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
        )
        
        # Determine Schema
        self.db_schema = "dev" if self.dev_mode else os.environ.get("DB_SCHEMA", "stock")
        if self.dev_mode:
            print(f"   >>> DEV MODE: Switching database schema to '{self.db_schema}'")
        
        self._conn_string = CONN_STRING = (
            f"postgresql://{os.environ.get('DB_USER')}:{os.environ.get('DB_PASSWORD')}@{os.environ.get('DB_HOST')}/{os.environ.get('DB_NAME', 'stock')}"
        )
        self._engine = engine = create_engine(
            self._conn_string,
            connect_args={
                "options": f"-c search_path={self.db_schema},stock,public"
            },
            pool_size=5,
            max_overflow=10,
            pool_timeout=30,
            pool_pre_ping=True,
        )
        pass

    def run_scan(self):
        self.tracker.start()
        try:
            # 1. Determine if this is a Fresh Run or a Resume/Simulation
            # If the user didn't pass a specific --motif_file, it's a fresh run.
            is_fresh_run = self.motif_file is None
            
            if is_fresh_run:
                print(">>> Fresh Run Detected: Cleaning up old motif files...")
                for f in ["motifs.pkl", "motifs_validated.pkl"]:
                    if os.path.exists(f):
                        os.remove(f)
                        print(f"    Removed old {f}")
            
            # DECISION: Do we need to run Phase 1 (Discovery)?
            # We run discovery if it's a fresh run OR if the required file doesn't exist.
            has_motif_file = self.motif_file and os.path.exists(self.motif_file)
            run_discovery = is_fresh_run or not has_motif_file
            
            if run_discovery:
                print("\n" + "═"*80)
                print(" PHASE 1: DISCOVERY (Finding Candidate Motifs)")
                print("═"*80 + "\n")
                logger.info("PHASE 1: DISCOVERY")
                self.tracker.set_phase("1/4", "PHASE 1: DISCOVERY")

                # Store original intent
                wants_validation = self.validate_mode
                
                # Configure for Discovery
                self.validate_mode = False 
                # (min_pattern_gains remains at default high value, e.g. 0.35)

                self.init_db()
                self.tracker.set_phase("2/4", "Fetching Symbols and Prices")
                self.symbols = self.get_large_cap_symbols()
                
                # Run the Search (Self-Join)
                self.run_distributed_motif_search()
                # This saves 'motifs.pkl'
                
                # Restore intent for Phase 2
                self.validate_mode = wants_validation
                self.motif_file = "motifs.pkl" # We just created this
                
                # If user didn't want validation, we are done
                if not self.validate_mode:
                    self.tracker.set_phase("3/4", "Processing Motifs")
                    results = self.process_motifs(current_window=self.lookback)
                    self.tracker.set_phase("4/4", "Scan Complete")
                    self.tracker.finish(success=True)
                    return results
            
            # PHASE 2: VALIDATION / SIMULATION
            if self.validate_mode:
                print("\n" + "═"*80)
                print(" PHASE 2: VALIDATION (Calculating True Win Rate)")
                print("═"*80 + "\n")
                logger.info("PHASE 2: VALIDATION")
                self.tracker.set_phase("Scan", "PHASE 2: VALIDATION")
                
                # Ensure we have symbols (if we skipped discovery)
                if not hasattr(self, 'symbols') or not self.symbols:
                    self.init_db()
                    self.symbols = self.get_large_cap_symbols()
                
                # Run the Search (Targeted: Motifs vs Full History)
                # run_distributed_motif_search will detect validate_mode=True
                # and automatically set min_pattern_gains = -1.0
                self.run_distributed_motif_search()
                
                self.tracker.set_phase("3/4", "Processing Motifs")
                results = self.process_motifs(
                    process_date=self.process_date, current_window=self.lookback
                )
                self.tracker.finish(success=True)
                return results

            # Fallback for Simulation Mode (just processing existing file without search)
            # This happens if run_discovery=False and validate_mode=False
            # e.g. python motif.py --motif_file x.pkl (Implies "Load and Process")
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
        logger.info(f"Ensuring database tables exist in schema '{self.db_schema}'...")
        self.tracker.set_phase("1/4", f"Ensuring database tables exist in schema '{self.db_schema}'...")
        with self._engine.begin() as conn:
            # Create Schema
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {self.db_schema}"))
            
            # Create Tables
            conn.execute(
                text("""
                CREATE TABLE IF NOT EXISTS explosive_motifs (
                    id BIGSERIAL PRIMARY KEY,
                    symbol_a TEXT NOT NULL,
                    window_a_days INTEGER NOT NULL,
                    start_date_a DATE NOT NULL,
                    end_date_a DATE NOT NULL,
                    symbol_b TEXT NOT NULL,
                    window_b_days INTEGER NOT NULL,
                    start_date_b DATE NOT NULL,
                    end_date_b DATE NOT NULL,
                    dtw_distance FLOAT NOT NULL,
                      future_30d_gain_a FLOAT NOT NULL,
                      future_30d_gain_b FLOAT NOT NULL,
                      discovered_at TIMESTAMP,
                      pattern_a_id TEXT,
                     pattern_b_id TEXT,
                     CONSTRAINT unique_pair UNIQUE(symbol_a, start_date_a, symbol_b, start_date_b)
                );

                CREATE INDEX IF NOT EXISTS idx_explosive_motifs_end_date_a_gain_b
                ON explosive_motifs (end_date_a, future_30d_gain_b);

                CREATE INDEX IF NOT EXISTS idx_explosive_motifs_end_date_b_gain_a
                ON explosive_motifs (end_date_b, future_30d_gain_a);
            """)
            )
        print("Database ready.")
        logger.info("Database ready.")
        self.tracker.set_phase("1/4", "Database ready.")

    # ————————————————————— Motif Engine —————————————————————
    def find_motifs(
        self,
        dataset,
        batch_size=1024,
        device="cpu",
        top_k=20,
        progress_callback=None,
        candidate_dataset=None,  # Changed from candidate_data
        sub_cache=None,
    ):
        """
        Runs all-to-all search.
        """
        data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        # Use the candidate dataset for searching, or self if not provided
        cand_dataset = candidate_dataset if candidate_dataset is not None else dataset
        all_data = cand_dataset.data
        all_meta_tensor = cand_dataset.meta_tensor

        results = []
        batch_idx = 0

        for batch_data, batch_indices_cpu in tqdm(
            data_loader,
            disable=True,  # Disable worker progress bars for clean output
        ):
            batch_data = batch_data.to(device)
            batch_indices = batch_indices_cpu.to(device)

            dists, matches = compute_batch_distances_masked(
                batch_data,
                all_data,
                batch_indices,
                0,
                query_meta_tensor=dataset.meta_tensor,
                cand_meta_tensor=all_meta_tensor,
            )

            # Move to CPU
            dists = dists.cpu().numpy()
            matches = matches.cpu().numpy()

            for i in range(len(dists)):
                query_idx = batch_indices_cpu[i].item()
                match_idx = matches[i].item()
                d = dists[i]

                if match_idx == -1 or d == float("inf"):
                    continue

                q_meta = dataset.meta[query_idx]
                m_meta = cand_dataset.meta[match_idx]

                q_key = (q_meta[0], q_meta[2], q_meta[1])
                m_key = (m_meta[0], m_meta[2], m_meta[1])

                results.append(
                    {
                        "query_idx": query_idx,
                        "match_idx": match_idx,
                        "distance": float(d),
                        "query_meta": q_meta,
                        "match_meta": m_meta,
                        "future_30d_gain_a": float(sub_cache.get(q_key, 1.0))
                        if sub_cache
                        else 1.0,
                        "future_30d_gain_b": float(sub_cache.get(m_key, 1.0))
                        if sub_cache
                        else 1.0,
                        "normalized_subseq_a": dataset.data[query_idx]
                        .cpu()
                        .numpy()
                        .tolist(),
                        "normalized_subseq_b": cand_dataset.data[match_idx]
                        .cpu()
                        .numpy()
                        .tolist(),
                        "start_date_a": q_meta[3],
                        "end_date_a": q_meta[4],
                        "start_date_b": m_meta[3],
                        "end_date_b": m_meta[4],
                        "window_a": q_meta[1],
                        "window_b": m_meta[1],
                    }
                )

            batch_idx += 1
            if progress_callback:
                progress_callback(batch_idx)

        # Sort by distance
        results.sort(key=lambda x: x["distance"])

        return results[:top_k]

    # -- Single Stock match
    def search_batch_distributed(
        self,
        batch_data,
        batch_indices,
        dataset_data,
        dataset_meta,
        dataset_meta_tensor,
        sub_cache,
        match_similiarity: float = 0.4,
    ):
        """
        For every single query in the batch, it answers the question:
        'Which historical pattern in the entire market looks almost identical to this one — and did it explode afterward?'

        How it works (the magic)
        How it works (the magic)

        1. Z-normalized shape comparison
            It compares every query to every candidate using fast approximate DTW (via matrix multiplication + Euclidean distance on normalized series).
        2. Finds the single best match for each query
            Using your compute_batch_distances_masked() — this is the GPU-accelerated 1-NN search with:
            - Self-match masking
            - Trivial match exclusion (same stock + overlapping time)
        3. Filters garbage
            → Only keeps extremely similar shapes (distance < 0.4 is very tight) {match_similiarity:float=.4}
        4. Builds a rich result dict for each high-quality match
        """

        device = "cuda" if torch.cuda.is_available() else "cpu"
        batch_data = batch_data.to(device)
        dists, matches = compute_batch_distances_masked(
            batch_data,
            dataset_data.to(device),
            batch_indices.to(device),
            0,
            query_meta_tensor=dataset_meta_tensor.to(device),
            cand_meta_tensor=dataset_meta_tensor.to(device),
        )
        dists = dists.cpu().numpy()
        matches = matches.cpu().numpy()

        results = []
        for j in range(len(dists)):
            if dists[j] >= match_similiarity:
                continue
            q_idx = batch_indices[j].item()
            m_idx = matches[j].item()
            q_meta = dataset_meta[q_idx]
            m_meta = dataset_meta[m_idx]

            # Filter self-matches and trivial matches (same stock, overlapping time)
            if q_meta[0] == m_meta[0]:
                time_diff = abs(q_meta[2] - m_meta[2])
                if time_diff < max(q_meta[1], m_meta[1]) // 2:
                    continue

            q_key = (q_meta[0], q_meta[2], q_meta[1])
            m_key = (m_meta[0], m_meta[2], m_meta[1])

            results.append(
                {
                    "distance": float(dists[j]),
                    "query_meta": q_meta,
                    "match_meta": m_meta,
                    "future_30d_gain_a": float(sub_cache.get(q_key, 1.0)),
                    "future_30d_gain_b": float(sub_cache.get(m_key, 1.0)),
                    "normalized_subseq_a": batch_data[j].cpu().numpy().tolist(),
                    "normalized_subseq_b": dataset_data[m_idx].cpu().numpy().tolist(),
                    "start_date_a": q_meta[3],
                    "end_date_a": q_meta[4],
                    "start_date_b": m_meta[3],
                    "end_date_b": m_meta[4],
                    "window_a": q_meta[1],
                    "window_b": m_meta[1],
                }
            )
        return results

    def _process_batch_results(self, q_idxs, m_idxs, d_vals, dataset, sub_cache):
        """Helper to process raw indices/distances into result dicts."""
        batch_results = []
        for k in range(len(q_idxs)):
            q_idx = int(q_idxs[k])
            m_idx = int(m_idxs[k])
            d = float(d_vals[k])

            q_sub = torch.from_numpy(dataset.data_np[q_idx])
            m_sub = torch.from_numpy(dataset.data_np[m_idx])

            # NEW: Same direction filter
            q_trend = q_sub[-1] - q_sub[0]
            m_trend = m_sub[-1] - m_sub[0]
            if torch.sign(q_trend) != torch.sign(m_trend):
                continue  # skip if one goes up and other down

            qm = dataset.meta[q_idx]
            mm = dataset.meta[m_idx]

            qkey = (qm[0], qm[2], qm[1])
            mkey = (mm[0], mm[2], mm[1])

            batch_results.append(
                {
                    "distance": d,
                    "query_meta": qm,
                    "match_meta": mm,
                    "symbol_a": qm[0],
                    "symbol_b": mm[0],
                    "future_30d_gain_a": float(sub_cache.get(qkey, 1.0)),
                    "future_30d_gain_b": float(sub_cache.get(mkey, 1.0)),
                    "start_date_a": qm[3],
                    "end_date_a": qm[4],
                    "start_date_b": mm[3],
                    "end_date_b": mm[4],
                    "window_a": qm[1],
                    "window_b": mm[1],
                    "normalized_subseq_a": q_sub.numpy().tolist(),
                    "normalized_subseq_b": m_sub.numpy().tolist(),
                }
            )
        return batch_results

    # ————————————————————— Search —————————————————————
    def get_large_cap_symbols(self):
        query = (
            f"SELECT symbol, market_cap "
            "FROM stock.symbols_info WHERE market_cap > 1000000000 AND quote_type = 'EQUITY' "
            "ORDER BY market_cap DESC "
            f"LIMIT {self.stock_limit}"
        )
        try:
            with self._engine.connect() as conn:
                df = pd.read_sql(query, conn)
            return df["symbol"].tolist()
        except Exception as e:
            print(f"Error fetching symbols: {e}")
            logger.error(f"Error fetching symbols: {e}")
            self.tracker.set_phase("2/4", f"Error fetching symbols: {e}")
            return []

    def run_distributed_motif_search(self):
        engine = create_engine(
            self._conn_string, pool_size=5, max_overflow=10, pool_recycle=3600
        )

        # ——————————————————————————————————————————————————————————————————————
        # 1. SETUP VALIDATION MODE (If Enabled)
        # ——————————————————————————————————————————————————————————————————————
        query_numpy = None
        query_meta_numpy = None
        query_ds = None  # Ensure scope visibility
        
        if self.validate_mode:
            print(f"\nVALIDATION MODE ENABLED: Loading motifs from {self.motif_file} as QUERIES...")
            logger.info(f"VALIDATION MODE ENABLED: Loading motifs from {self.motif_file} as QUERIES...")
            self.tracker.set_phase("Scan", "VALIDATION MODE ENABLED")
            
            # 1a. Override Gain Filter to fetch ALL history (Losers included)
            print("   >>> OVERRIDING min_pattern_gains to -1.0 to include LOSERS for validation.")
            self.min_pattern_gains = -1.0
            
            # 1b. Load Query Motifs
            if not self.motif_file or not os.path.exists(self.motif_file):
                 raise FileNotFoundError(f"Cannot run validation mode: Motif file {self.motif_file} not found.")
                 
            with open(self.motif_file, "rb") as f:
                raw_motifs = pickle.load(f)
            
            print(f"   Loaded {len(raw_motifs):,} query motifs.")
            
            # 1c. Convert Queries to Dataset Format (Numpy) - WITH DEDUPLICATION
            query_subs = []
            seen_queries = set()
            
            for m in raw_motifs:
                # Deduplication Key
                sym = m["symbol_a"]
                start = m["start_date_a"]
                # Motif structure stores metadata in query_meta tuple
                # Index 2 is the original start_idx
                real_start_idx = m["query_meta"][2] if "query_meta" in m else 0
                win = m["window_a_days"] if "window_a_days" in m else m["window_a"]
                
                if (sym, start, win) in seen_queries:
                    continue
                seen_queries.add((sym, start, win))
            
                # We validate 'normalized_subseq_a' (the pattern shape)
                d = np.array(m["normalized_subseq_a"], dtype=np.float32)
                query_subs.append({
                    "data": d,
                    "symbol": sym,
                    "m": win,
                    "start_idx": real_start_idx, # Use actual index for exclusion logic
                    "start_date": start,
                    "end_date": m["end_date_a"]
                })
            
            print(f"   Deduplication: Reduced {len(raw_motifs):,} raw matches to {len(query_subs):,} unique patterns.")
            
            query_ds = AllSubsequencesDataset(query_subs, common_len=100)
            query_numpy = query_ds.data_np
            query_meta_numpy = query_ds.meta_tensor.numpy()
            # Do NOT delete query_ds wrapper here if we need it later for meta lookups
            
            print("   Query dataset prepared.")


        # ——————————————————————————————————————————————————————————————————————
        # 2. FETCH CANDIDATES (The Search Space)
        # ——————————————————————————————————————————————————————————————————————
        symbols = [s for s in self.symbols if s != "GOOG"]

        print("Fetching prices for all stocks (Candidates)...")
        logger.info("Fetching prices for all stocks (Candidates)...")
        self.tracker.set_phase("2/4", "Fetching prices for all stocks")
        self.tracker.reset_processed()
        self.tracker.set_total_records(len(symbols))
        
        prices_dict = {}
        for sym in self.tracker.get_tqdm(symbols, desc="Fetching prices"):
            try:
                sql_str = (
                    f"SELECT date, adj_close as close "
                    "FROM stock.prices_daily "
                    f"WHERE symbol = '{sym}' AND date >= '{self.start_date}' ORDER BY date"
                )
                with engine.connect() as conn:
                    df = pd.read_sql(sql_str, conn)
                if len(df) >= 300:
                    prices_dict[sym] = (
                        df["close"].values.astype(np.float64).tolist(),
                        df["date"].values.tolist(),
                    )
            except Exception as e:
                print(f"Error fetching {sym}: {e}")

        if not prices_dict:
            print("No valid price data found.")
            return []

        print(f"Fetched prices for {len(prices_dict)} stocks")
        
        # Generator for streaming extraction (Yields BATCHES per stock to save memory)
        def stream_all_subsequences_batched(prices_dict):
            self.tracker.set_phase("2/4", "Extracting Subsequences")
            self.tracker.reset_processed()
            with self.tracker.get_tqdm(
                total=len(prices_dict), desc="Stocks → Subs"
            ) as pbar:
                with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
                    future_to_sym = {
                        executor.submit(
                            extract_strong_moves_only,
                            sym,
                            prices_dict[sym][0],
                            prices_dict[sym][1],
                            self.windows,
                            self.min_pattern_gains,
                            self.max_pattern_gains,
                        ): sym
                        for sym in prices_dict
                    }
                    for future in as_completed(future_to_sym):
                        try:
                            subs = future.result()
                            if subs:
                                yield subs # Yield the whole list for this stock
                        except Exception as exc:
                            logger.error(f"Generated an exception: {exc}")
                        pbar.update(1)

        # STREAMING MEMORY OPTIMIZATION
        # Instead of building one giant list of dicts (which crashes RAM),
        # we build compact Numpy arrays incrementally.
        
        data_arrays_list = [] # List of (N_stock, 100) arrays
        meta_list = []        # List of tuples
        sub_cache = {}        # Dict for gains
        
        print("   Streaming results into compact memory structure...")
        
        for stock_subs in stream_all_subsequences_batched(prices_dict):
            # 1. Update Cache
            for sub in stock_subs:
                sub_cache[(sub["symbol"], sub["start_idx"], sub["m"])] = sub.get("future_30d_gain")
            
            # 2. Extract Meta
            # Tuple: (Symbol, Window, StartIdx, StartDate, EndDate)
            stock_meta = [
                (s["symbol"], s["m"], s["start_idx"], s.get("start_date"), s.get("end_date"))
                for s in stock_subs
            ]
            meta_list.extend(stock_meta)
            
            # 3. Extract Data (float32)
            # Stack into one block for this stock
            stock_data = np.stack([s["data"] for s in stock_subs])
            data_arrays_list.append(stock_data)
            
            # 4. FREE MEMORY
            del stock_subs
            # Python's GC handles the rest

        if not data_arrays_list:
            return []
            
        # Concatenate all stock blocks into one giant array
        data_numpy = np.concatenate(data_arrays_list)
        
        # Free intermediate list
        del data_arrays_list
        del prices_dict
        import gc
        gc.collect()
        
        print("   Memory cleanup: Freed raw lists. Creating Dataset...")

        # Create Dataset using pre-computed arrays
        dataset = AllSubsequencesDataset(data_np=data_numpy, meta_list=meta_list)
        
        # --- MEMORY OPTIMIZATION END ---

        # Candidate Data (Zero-Copy)
        # dataset.data_np IS data_numpy (same reference)
        meta_tensor_numpy = dataset.meta_tensor.numpy()

        del dataset.data
        del dataset.meta_tensor
        gc.collect()
        
        total_candidates = len(data_numpy)
        print(f"   Total Candidate Subsequences: {total_candidates:,}")

        # ——————————————————————————————————————————————————————————————————————
        # 3. CONFIGURE BATCHING
        # ——————————————————————————————————————————————————————————————————————
        
        # If Discovery Mode: Queries = Candidates (Self-Join)
        # If Validation Mode: Queries = Loaded Motifs
        
        if self.validate_mode:
            queries_source = query_numpy
            queries_meta = query_meta_numpy
            # We can use larger batches for queries since they are distinct from the massive candidate set
            # BUT smaller batches give better progress visibility (approx 71 batches for 35k queries)
            batch_size = 500 
        else:
            queries_source = data_numpy # Self-join
            queries_meta = meta_tensor_numpy
            # Adaptive batch sizing for N^2 safety
            target_items_per_batch = 15000
            n_batches = int(total_candidates / target_items_per_batch)
            n_batches = max(10, min(n_batches, 300))
            batch_size = (total_candidates + n_batches - 1) // n_batches
        
        total_queries = len(queries_source)
        batch_ranges = [
            (i, min(i + batch_size, total_queries)) for i in range(0, total_queries, batch_size)
        ]

        print(f"Launching motif search ({'VALIDATION' if self.validate_mode else 'DISCOVERY'})...")
        print(f"   Queries: {total_queries:,}")
        print(f"   Candidates: {total_candidates:,}")
        print(f"   Batches: {len(batch_ranges)}")
        
        all_motifs = []
        self.tracker.reset_processed()

        # ——————————————————————————————————————————————————————————————————————
        # 4. EXECUTE SEARCH (With Conditional Incremental Flush)
        # ——————————————————————————————————————————————————————————————————————
        
        # We must flush results to DB incrementally ONLY in Validation Mode to avoid OOM.
        # In Discovery Mode, we need to keep results in RAM to save 'motifs.pkl'.
        first_flush = True
        
        def flush_results(results_list):
            nonlocal first_flush
            if not results_list:
                return
            
            # Convert to DataFrame
            df = pd.DataFrame(results_list)
            
            # Basic formatting (Rename/Filter)
            if "distance" in df.columns:
                df.rename(columns={"distance": "dtw_distance"}, inplace=True)
            
            # Calculate Dates
            if self.process_date:
                today = pd.Timestamp(self.process_date)
            else:
                today = pd.Timestamp(dt.now().date())

            df["end_date_a"] = pd.to_datetime(df["end_date_a"])
            df["end_date_b"] = pd.to_datetime(df["end_date_b"])
            df["days_a_old"] = (today - df["end_date_a"]).dt.days
            df["days_b_old"] = (today - df["end_date_b"]).dt.days
            
            # Save Logic
            # In Validation Mode, we save everything.
            bg = self.break_out_gains
            if self.validate_mode:
                 mask = pd.Series(True, index=df.index)
            else:
                 # Re-implement filter logic for Discovery (should match process_motifs)
                 df["is_live_a"] = (df["days_a_old"] <= self.lookback) & (df["days_a_old"] >= 0)
                 df["is_live_b"] = (df["days_b_old"] <= self.lookback) & (df["days_b_old"] >= 0)
                 cond_hist = (df["future_30d_gain_a"] >= bg) & (df["future_30d_gain_b"] >= bg)
                 cond_live_a = (df["is_live_a"]) & (df["future_30d_gain_b"] >= bg)
                 cond_live_b = (df["is_live_b"]) & (df["future_30d_gain_a"] >= bg)
                 mask = cond_hist | cond_live_a | cond_live_b
            
            df_save = df[mask].copy()
            if df_save.empty:
                return

            # IDENTITY FILTER: Remove self-matches (Same stock, same date)
            # These are inevitable in Validation Mode and must be stripped.
            df_save = df_save[~((df_save["symbol_a"] == df_save["symbol_b"]) & (df_save["start_date_a"] == df_save["start_date_b"]))]
            if df_save.empty:
                return

            # Add discovered_at
            cst = pytz.timezone("US/Central")
            df_save["discovered_at"] = dt.now(cst).strftime("%Y-%m-%d %H:%M:%S")
            
            # Rename columns
            df_save.rename(
                columns={"window_a": "window_a_days", "window_b": "window_b_days"},
                inplace=True,
            )
            
            # CLEAN KEYS & DEDUPLICATE
            df_save = df_save.dropna(subset=["symbol_a", "start_date_a", "symbol_b", "start_date_b"])
            df_save["symbol_a"] = df_save["symbol_a"].astype(str)
            df_save["start_date_a"] = df_save["start_date_a"].astype(str)
            df_save["symbol_b"] = df_save["symbol_b"].astype(str)
            df_save["start_date_b"] = df_save["start_date_b"].astype(str)

            # Sort by distance to keep the best match when deduplicating
            df_save = df_save.sort_values("dtw_distance", ascending=True)
            df_save = df_save.drop_duplicates(
                subset=["symbol_a", "start_date_a", "symbol_b", "start_date_b"],
                keep="first"
            )

            # Generate IDs
            df_save["pattern_a_id"] = (
                df_save["symbol_a"] + "_" + df_save["end_date_a"].dt.strftime("%Y-%m-%d") + "_" + df_save["window_a_days"].astype(str)
            )
            df_save["pattern_b_id"] = (
                df_save["symbol_b"] + "_" + df_save["end_date_b"].dt.strftime("%Y-%m-%d") + "_" + df_save["window_b_days"].astype(str)
            )

            # Deduplicate Pair
            p_a = df_save["pattern_a_id"]
            p_b = df_save["pattern_b_id"]
            df_save["pair_sig"] = np.where(p_a < p_b, p_a + "|" + p_b, p_b + "|" + p_a)
            df_save = df_save.drop_duplicates(subset=["pair_sig"])
            
            # Drop extras
            df_save = df_save.drop(
                columns=["query_meta", "match_meta", "days_a_old", "days_b_old", "is_live_a", "is_live_b", "pair_sig", "normalized_subseq_a", "normalized_subseq_b"],
                errors="ignore",
            )
            
            # DB Write
            # Use a 'loading' table to allow zero-downtime atomic swap at the end
            loading_table = "explosive_motifs_loading"
            
            if first_flush:
                with self._engine.begin() as conn:
                    conn.execute(text(f"CREATE TABLE IF NOT EXISTS {loading_table} (LIKE explosive_motifs INCLUDING ALL)"))
                    conn.execute(text(f"TRUNCATE TABLE {loading_table}"))
                first_flush = False
            
            self.fast_to_sql(df_save, loading_table)
            
        # ----------------------------------------------------------------------
        
        all_motifs = []
        flush_interval = 2 # Flush every 2 batches
        
        with self.tracker.get_tqdm(
            total=len(batch_ranges),
            desc="GPU Batches",
            bar_format="{l_bar}{bar} | {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
        ) as pbar:
            for i, (start, end) in enumerate(batch_ranges):
                
                # Get the query batch
                q_batch = queries_source[start:end]
                q_indices_global = np.arange(start, end) # Indices relative to the Query Source
                
                # Process Batch
                q_out_idxs, m_out_idxs, d_vals = process_batch_gpu(
                    q_batch, 
                    q_indices_global,
                    data_numpy,
                    meta_tensor_numpy,
                    query_meta_tensor=queries_meta[start:end], # Slice to match batch
                    distance_threshold=self.distance_threshold
                )
                
                if self.validate_mode:
    def run_distributed_motif_search(self):
        engine = create_engine(
            self._conn_string, pool_size=5, max_overflow=10, pool_recycle=3600
        )

        # ——————————————————————————————————————————————————————————————————————
        # 1. SETUP VALIDATION MODE (If Enabled)
        # ——————————————————————————————————————————————————————————————————————
        query_numpy = None
        query_meta_numpy = None
        query_ds = None  # Ensure scope visibility
        
        if self.validate_mode:
            print(f"\nVALIDATION MODE ENABLED: Loading motifs from {self.motif_file} as QUERIES...")
            logger.info(f"VALIDATION MODE ENABLED: Loading motifs from {self.motif_file} as QUERIES...")
            self.tracker.set_phase("Scan", "VALIDATION MODE ENABLED")
            
            # 1a. Override Gain Filter to fetch ALL history (Losers included)
            print("   >>> OVERRIDING min_pattern_gains to -1.0 to include LOSERS for validation.")
            self.min_pattern_gains = -1.0
            
            # 1b. Load Query Motifs
            if not self.motif_file or not os.path.exists(self.motif_file):
                 raise FileNotFoundError(f"Cannot run validation mode: Motif file {self.motif_file} not found.")
                 
            with open(self.motif_file, "rb") as f:
                raw_motifs = pickle.load(f)
            
            print(f"   Loaded {len(raw_motifs):,} query motifs.")
            
            # 1c. Convert Queries to Dataset Format (Numpy) - WITH DEDUPLICATION
            query_subs = []
            seen_queries = set()
            
            for m in raw_motifs:
                # Deduplication Key
                sym = m["symbol_a"]
                start = m["start_date_a"]
                # Motif structure stores metadata in query_meta tuple
                # Index 2 is the original start_idx
                real_start_idx = m["query_meta"][2] if "query_meta" in m else 0
                win = m["window_a_days"] if "window_a_days" in m else m["window_a"]
                
                if (sym, start, win) in seen_queries:
                    continue
                seen_queries.add((sym, start, win))
            
                # We validate 'normalized_subseq_a' (the pattern shape)
                d = np.array(m["normalized_subseq_a"], dtype=np.float32)
                query_subs.append({
                    "data": d,
                    "symbol": sym,
                    "m": win,
                    "start_idx": real_start_idx, # Use actual index for exclusion logic
                    "start_date": start,
                    "end_date": m["end_date_a"]
                })
            
            print(f"   Deduplication: Reduced {len(raw_motifs):,} raw matches to {len(query_subs):,} unique patterns.")
            
            query_ds = AllSubsequencesDataset(query_subs, common_len=100)
            query_numpy = query_ds.data_np
            query_meta_numpy = query_ds.meta_tensor.numpy()
            
            print("   Query dataset prepared.")


        # ——————————————————————————————————————————————————————————————————————
        # 2. BATCHED MARKET SEARCH (Prevents System RAM OOM)
        # ——————————————————————————————————————————————————————————————————————
        symbols_to_process = [s for s in self.symbols if s != "GOOG"]
        stock_batch_size = 600 # Process 600 stocks at a time (~10M candidates max)
        
        first_flush = True
        all_symbols_results = [] # Used only in Discovery mode
        
        # Split symbols into batches
        symbol_batches = [symbols_to_process[i:i + stock_batch_size] for i in range(0, len(symbols_to_process), stock_batch_size)]
        
        print(f"Starting batched market search ({len(symbol_batches)} market chunks)...")

        for batch_idx, current_symbols in enumerate(symbol_batches):
            print(f"\n>>> PROCESSING MARKET CHUNK {batch_idx+1}/{len(symbol_batches)} ({len(current_symbols)} stocks)")
            
            # 2a. Fetch Prices for this batch
            prices_dict = {}
            for sym in current_symbols:
                try:
                    sql_str = (
                        f"SELECT date, adj_close as close "
                        "FROM stock.prices_daily "
                        f"WHERE symbol = '{sym}' AND date >= '{self.start_date}' ORDER BY date"
                    )
                    with engine.connect() as conn:
                        df = pd.read_sql(sql_str, conn)
                    if len(df) >= 300:
                        prices_dict[sym] = (
                            df["close"].values.astype(np.float64).tolist(),
                            df["date"].values.tolist(),
                        )
                except Exception as e:
                    print(f"Error fetching {sym}: {e}")

            if not prices_dict:
                continue

            # 2b. Extract Subsequences for this batch
            def stream_all_subsequences_batched_local(prices_dict):
                with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
                    future_to_sym = {
                        executor.submit(
                            extract_strong_moves_only,
                            sym,
                            prices_dict[sym][0],
                            prices_dict[sym][1],
                            self.windows,
                            self.min_pattern_gains,
                            self.max_pattern_gains,
                        ): sym
                        for sym in prices_dict
                    }
                    for future in as_completed(future_to_sym):
                        try:
                            subs = future.result()
                            if subs:
                                yield subs
                        except Exception as exc:
                            logger.error(f"Generated an exception: {exc}")

            data_arrays_list = [] 
            meta_list = []        
            sub_cache = {}        
            
            for stock_subs in stream_all_subsequences_batched_local(prices_dict):
                for sub in stock_subs:
                    sub_cache[(sub["symbol"], sub["start_idx"], sub["m"])] = sub.get("future_30d_gain")
                
                stock_meta = [
                    (s["symbol"], s["m"], s["start_idx"], s.get("start_date"), s.get("end_date"))
                    for s in stock_subs
                ]
                meta_list.extend(stock_meta);
                
                stock_data = np.stack([s["data"] for s in stock_subs])
                data_arrays_list.append(stock_data)
                del stock_subs

            if not data_arrays_list:
                continue
                
            data_numpy = np.concatenate(data_arrays_list)
            del data_arrays_list
            del prices_dict
            gc.collect()
            
            dataset = AllSubsequencesDataset(data_np=data_numpy, meta_list=meta_list)
            meta_tensor_numpy = dataset.meta_tensor.numpy()
            
            del dataset.data
            del dataset.meta_tensor
            gc.collect()
            
            total_candidates = len(data_numpy)
            print(f"   Candidates in this chunk: {total_candidates:,}")

            # 2c. Configure Batching for Search
            if self.validate_mode:
                queries_source = query_numpy
                queries_meta = query_meta_numpy
                search_batch_size = 500 
            else:
                queries_source = data_numpy # Self-join
                queries_meta = meta_tensor_numpy
                target_items_per_batch = 15000
                n_batches = int(total_candidates / target_items_per_batch)
                n_batches = max(10, min(n_batches, 300))
                search_batch_size = (total_candidates + n_batches - 1) // n_batches
            
            total_queries = len(queries_source)
            batch_ranges = [
                (i, min(i + search_batch_size, total_queries)) for i in range(0, total_queries, search_batch_size)
            ]

            # 2d. Helper: Flush
            def flush_results_local(results_list):
                nonlocal first_flush
                if not results_list:
                    return
                
                df = pd.DataFrame(results_list)
                if "distance" in df.columns:
                    df.rename(columns={"distance": "dtw_distance"}, inplace=True)
                
                if self.process_date:
                    today = pd.Timestamp(self.process_date)
                else:
                    today = pd.Timestamp(dt.now().date())

                df["end_date_a"] = pd.to_datetime(df["end_date_a"])
                df["end_date_b"] = pd.to_datetime(df["end_date_b"])
                
                bg = self.break_out_gains
                if self.validate_mode:
                     mask = pd.Series(True, index=df.index)
                else:
                     cond_hist = (df["future_30d_gain_a"] >= bg) & (df["future_30d_gain_b"] >= bg)
                     mask = cond_hist
                
                df_save = df[mask].copy()
                if df_save.empty:
                    return

                df_save = df_save[~((df_save["symbol_a"] == df_save["symbol_b"]) & (df_save["start_date_a"] == df_save["start_date_b"]))]
                if df_save.empty:
                    return

                cst = pytz.timezone("US/Central")
                df_save["discovered_at"] = dt.now(cst).strftime("%Y-%m-%d %H:%M:%S")
                df_save.rename(columns={"window_a": "window_a_days", "window_b": "window_b_days"}, inplace=True)
                df_save = df_save.dropna(subset=["symbol_a", "start_date_a", "symbol_b", "start_date_b"])
                df_save["symbol_a"] = df_save["symbol_a"].astype(str)
                df_save["start_date_a"] = df_save["start_date_a"].astype(str)
                df_save["symbol_b"] = df_save["symbol_b"].astype(str)
                df_save["start_date_b"] = df_save["start_date_b"].astype(str)

                df_save = df_save.sort_values("dtw_distance", ascending=True)
                df_save = df_save.drop_duplicates(subset=["symbol_a", "start_date_a", "symbol_b", "start_date_b"], keep="first")

                df_db = df_save.drop(columns=["query_meta", "match_meta", "pair_sig", "normalized_subseq_a", "normalized_subseq_b", "days_a_old", "days_b_old", "is_live_a", "is_live_b"], errors="ignore")
                
                loading_table = "explosive_motifs_loading"
                if first_flush:
                    with self._engine.begin() as conn:
                        conn.execute(text(f"CREATE TABLE IF NOT EXISTS {loading_table} (LIKE explosive_motifs INCLUDING ALL)"))
                        conn.execute(text(f"TRUNCATE TABLE {loading_table}"))
                    first_flush = False
                
                self.fast_to_sql(df_db, loading_table)

            # 2e. Execute GPU Search for this batch of symbols
            current_batch_results = []
            flush_interval = 5 # Flush every 5 batches
            
            with self.tracker.get_tqdm(total=len(batch_ranges), desc=f"GPU (Chunk {batch_idx+1})") as pbar:
                for i, (start, end) in enumerate(batch_ranges):
                    q_batch = queries_source[start:end]
                    q_indices_global = np.arange(start, end)
                    
                    q_out_idxs, m_out_idxs, d_vals = process_batch_gpu(
                        q_batch, q_indices_global, data_numpy, meta_tensor_numpy,
                        query_meta_tensor=queries_meta[start:end], distance_threshold=self.distance_threshold
                    )
                    
                    for k in range(len(q_out_idxs)):
                        q_idx, m_idx, d = int(q_out_idxs[k]), int(m_out_idxs[k]), float(d_vals[k])
                        qm = query_ds.meta[q_idx] if self.validate_mode else dataset.meta[q_idx]
                        mm = dataset.meta[m_idx]
                        qkey, mkey = (qm[0], qm[2], qm[1]), (mm[0], mm[2], mm[1])
                        
                        res = {
                            "distance": d, "query_meta": qm, "match_meta": mm, "symbol_a": qm[0], "symbol_b": mm[0],
                            "future_30d_gain_a": 0.0, "future_30d_gain_b": float(sub_cache.get(mkey, 0.0)),
                            "start_date_a": qm[3], "end_date_a": qm[4], "start_date_b": mm[3], "end_date_b": mm[4],
                            "window_a": qm[1], "window_b": mm[1]
                        }
                        
                        if not self.validate_mode:
                            # Discovery Mode needs shape data for motifs.pkl
                            res["normalized_subseq_a"] = data_numpy[q_idx].tolist()
                            res["normalized_subseq_b"] = data_numpy[m_idx].tolist()
                            res["future_30d_gain_a"] = float(sub_cache.get(qkey, 1.0))
                            
                        current_batch_results.append(res)
                    
                    pbar.update(1);
                    if self.validate_mode and (i + 1) % flush_interval == 0:
                        flush_results_local(current_batch_results)
                        current_batch_results = []
            
            # End of symbol batch
            if self.validate_mode:
                flush_results_local(current_batch_results)
            else:
                all_symbols_results.extend(current_batch_results)
            
            # AGGRESSIVE CLEANUP before next symbol batch
            del data_numpy
            del dataset
            del sub_cache
            del meta_list
            gc.collect()
            torch.cuda.empty_cache()

        # ——————————————————————————————————————————————————————————————————————
        # 3. FINALIZE (Atomic Swap or Save Pickle)
        # ——————————————————————————————————————————————————————————————————————
        if self.validate_mode:
            if not first_flush:
                 print("\n   Search complete. Performing atomic table swap...")
                 with self._engine.begin() as conn:
                     conn.execute(text("TRUNCATE TABLE explosive_motifs"))
                     conn.execute(text("INSERT INTO explosive_motifs SELECT * FROM explosive_motifs_loading"))
                     conn.execute(text("DROP TABLE explosive_motifs_loading"))
                 print("   Database updated successfully.")
            return []
        else:
            # Discovery Mode Finalize
            self.motifs = all_symbols_results
            self.save_motifs("motifs.pkl")
            print(f"   Found {len(self.motifs):,} high-quality explosive motifs!")
            return self.motifs
                        
                else:
                    batch_results = self._process_batch_results(
                        q_out_idxs, m_out_idxs, d_vals, dataset, sub_cache
                    )
                    all_motifs.extend(batch_results)
                    
                pbar.update(1)
                
                # Check Flush - ONLY IN VALIDATION MODE
                if self.validate_mode and (i + 1) % flush_interval == 0:
                    flush_results(all_motifs)
                    all_motifs = [] # Clear RAM

        # Final Flush - ONLY IN VALIDATION MODE
        if self.validate_mode and all_motifs:
            flush_results(all_motifs)
            all_motifs = []

        # ATOMIC SWAP: Now that the run is 100% complete, swap the tables
        if not first_flush: # If we actually wrote something
             print("\n   Search complete. Performing atomic table swap...")
             with self._engine.begin() as conn:
                 conn.execute(text("TRUNCATE TABLE explosive_motifs"))
                 conn.execute(text("INSERT INTO explosive_motifs SELECT * FROM explosive_motifs_loading"))
                 conn.execute(text("DROP TABLE explosive_motifs_loading"))
             print("   Database updated successfully.")

        # --- MEMORY OPTIMIZATION START ---
        del dataset
        del sub_cache
        if self.validate_mode:
            del query_numpy
            del query_meta_numpy
            
        gc.collect()
        print("   Memory cleanup: Freed datasets.")
        # --- MEMORY OPTIMIZATION END ---
        
        # Discovery Mode: Save 'motifs.pkl' (all_motifs is full)
        # Validation Mode: all_motifs is empty (already saved to DB)
        
        self.motifs = all_motifs 

        if not self.validate_mode:
            self.save_motifs("motifs.pkl")
            print(f"   Found {len(all_motifs):,} high-quality explosive motifs!")
            return all_motifs
        else:
            print("   Validation complete. Results saved to database.")
            return [] 


    def fast_to_sql(self, df, table_name):
        """
        Writes DataFrame to Postgres using COPY protocol with ON CONFLICT DO NOTHING.
        """
        raw_conn = self._engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                # 1. Create a temporary table with the same structure
                temp_table = f"temp_{table_name}_{int(time.time())}"
                cur.execute(f"CREATE TEMP TABLE {temp_table} (LIKE {table_name} INCLUDING ALL)")
                # Remove the PRIMARY KEY constraint from temp table to allow COPY to succeed
                # even if there are duplicates within the batch (we'll handle them in the INSERT)
                cur.execute(f"ALTER TABLE {temp_table} DROP CONSTRAINT IF EXISTS {temp_table}_pkey")

                # 2. COPY into the temporary table
                output = io.StringIO()
                df.to_csv(output, sep="\t", header=False, index=False)
                output.seek(0)
                cols = ", ".join([f'"{c}"' for c in df.columns])
                sql = f"COPY {temp_table} ({cols}) FROM STDIN WITH (FORMAT CSV, DELIMITER '\t', NULL '')"
                cur.copy_expert(sql, output)

                # 3. Insert into the real table with conflict handling
                insert_sql = f"""
                    INSERT INTO {table_name} ({cols})
                    SELECT {cols} FROM {temp_table}
                    ON CONFLICT (symbol_a, start_date_a, symbol_b, start_date_b) DO NOTHING
                """
                cur.execute(insert_sql)
            raw_conn.commit()
        except Exception as e:
            print(f"Error in fast_to_sql: {e}")
            logger.error(f"Error in fast_to_sql: {e}")
            raw_conn.rollback()
            raise
        finally:
            raw_conn.close()

    def save_motifs(self, filepath: str):
        """Saves the current motifs list to a pickle file."""
        if not self.motifs:
            print("No motifs to save.")
            logger.info("No motifs to save.")
            self.tracker.set_phase("3/4", "No motifs to save.")
            return
        print(f"Saving {len(self.motifs):,} motifs to {filepath}...")
        logger.info(f"Saving {len(self.motifs):,} motifs to {filepath}...")
        self.tracker.set_phase(
            "Scan", f"Saving {len(self.motifs):,} motifs to {filepath}..."
        )
        with open(filepath, "wb") as f:
            pickle.dump(self.motifs, f)
        print("Saved.")
        logger.info("Saved.")
        self.tracker.set_phase("3/4", "Saved.")

    def load_motifs(self, filepath: str):
        """Loads motifs from a pickle file."""
        print(f"Loading motifs from {filepath}...")
        logger.info(f"Loading motifs from {filepath}...")
        self.tracker.set_phase("3/4", f"Loading motifs from {filepath}...")
        with open(filepath, "rb") as f:
            self.motifs = pickle.load(f)
        print(f"Loaded {len(self.motifs):,} motifs.")
        logger.info(f"Loaded {len(self.motifs):,} motifs.")
        self.tracker.set_phase("3/4", f"Loaded {len(self.motifs):,} motifs.")

    def process_motifs(
        self,
        current_window: int = 10,
        process_date: str | None = None,
    ):
        # Optimization: Only process motifs in memory if they exist (Discovery mode)
        if self.motifs:
            is_simulation = process_date is not None
            clear_motifs = not is_simulation
            save_historical = not is_simulation

            print(f"Processing {len(self.motifs):,} raw matches...")
            df = pd.DataFrame(self.motifs)
            if clear_motifs:
                self.motifs = None
                gc.collect()

            if "distance" in df.columns:
                df.rename(columns={"distance": "dtw_distance"}, inplace=True)

            df = df[df["dtw_distance"] <= self.distance_threshold].copy()
            
            if process_date:
                today = pd.Timestamp(process_date)
            else:
                today = pd.Timestamp(dt.now().date())

            df["end_date_a"] = pd.to_datetime(df["end_date_a"])
            df["end_date_b"] = pd.to_datetime(df["end_date_b"])
            df["days_a_old"] = (today - df["end_date_a"]).dt.days
            df["days_b_old"] = (today - df["end_date_b"]).dt.days
            df["is_live_a"] = (df["days_a_old"] <= current_window) & (df["days_a_old"] >= 0)
            df["is_live_b"] = (df["days_b_old"] <= current_window) & (df["days_b_old"] >= 0)

            bg = self.break_out_gains
            cond_hist = (df["future_30d_gain_a"] >= bg) & (df["future_30d_gain_b"] >= bg)
            cond_live_a = (df["is_live_a"]) & (df["future_30d_gain_b"] >= bg)
            cond_live_b = (df["is_live_b"]) & (df["future_30d_gain_a"] >= bg)

            if self.validate_mode:
                mask_save = pd.Series(True, index=df.index)
            else:
                mask_save = cond_hist | cond_live_a | cond_live_b
            
            df_save = df[mask_save].copy()
            cst = pytz.timezone("US/Central")
            df_save["discovered_at"] = dt.now(cst).strftime("%Y-%m-%d %H:%M:%S")
            df_save.rename(columns={"window_a": "window_a_days", "window_b": "window_b_days"}, inplace=True)
            df_save = df_save.dropna(subset=["symbol_a", "start_date_a", "symbol_b", "start_date_b"])
            
            # Sort/Dedupe for DB safety
            df_save = df_save.sort_values("dtw_distance", ascending=True)
            df_save = df_save.drop_duplicates(subset=["symbol_a", "start_date_a", "symbol_b", "start_date_b"])

            if save_historical:
                print(f"   Saving {len(df_save):,} deduplicated records to database...")
                
                # Cleanup extra columns that aren't in the DB schema
                drop_cols = [
                    "query_meta", "match_meta", "pair_sig", 
                    "normalized_subseq_a", "normalized_subseq_b",
                    "days_a_old", "days_b_old", "is_live_a", "is_live_b"
                ]
                df_db = df_save.drop(columns=drop_cols, errors="ignore")
                
                # Note: Full scan uses atomic swap in run_distributed_motif_search.
                # This call is for simulations/edge cases.
                self.fast_to_sql(df_db, "explosive_motifs")

        # ——————————————————————————————————————————————————————————————————————
        # FINAL QUALITY REPORT (Webapp Style: Win Rate > 50%, Return > 10%)
        # ——————————————————————————————————————————————————————————————————————
        print("\n" + "═"*80)
        print(" QUALIFIED MOTIF REPORT (Win Rate > 50%, Avg Return > 10%)")
        print("═"*80)

        # Query to calculate true stats from the bias-free database
        report_query = f"""
            SELECT 
                symbol_a as symbol,
                start_date_a as date,
                window_a_days as window,
                count(*) as match_count,
                avg(future_30d_gain_b) * 100 as avg_return_pct,
                (count(CASE WHEN future_30d_gain_b >= {self.break_out_gains} THEN 1 END)::float / count(*)) * 100 as win_rate_pct
            FROM explosive_motifs
            GROUP BY 1, 2, 3
            HAVING avg(future_30d_gain_b) > 0.10 
               AND (count(CASE WHEN future_30d_gain_b >= {self.break_out_gains} THEN 1 END)::float / count(*)) > 0.5
            ORDER BY win_rate_pct DESC, avg_return_pct DESC
            LIMIT 50;
        """
        
        try:
            df_qual = pd.read_sql(report_query, self._engine)
            if not df_qual.empty:
                for _, row in df_qual.iterrows():
                    print(
                        f"   {row.symbol:8} ({row.date}) | Window: {row.window:3}d "
                        f"| Matches: {int(row.match_count):3} "
                        f"| Win Rate: {row.win_rate_pct:5.1f}% "
                        f"| Avg Return: +{row.avg_return_pct:5.1f}%"
                    )
            else:
                print("   No motifs met the qualified thresholds (Win Rate > 50% and Return > 10%).")
        except Exception as e:
            print(f"   Error generating report: {e}")

        # ——————————————————————————————————————————————————————————————————————
        # LIVE BREAKOUTS DETECTED (Recent Matches)
        # ——————————————————————————————————————————————————————————————————————
        if process_date:
            target_date = pd.to_datetime(process_date).date()
        else:
            target_date = pd.Timestamp.now().date()

        print("\n" + "═"*80)
        print(f" LIVE BREAKOUTS DETECTED (As of {target_date})")
        print("═"*80)

        query_live = f"SELECT * FROM stock.get_live_breakouts('{target_date}'::date, {self.lookback}, {self.break_out_gains}, {self.min_match_count})"
        try:
            df_live = pd.read_sql(query_live, self._engine)
            if not df_live.empty:
                for _, row in df_live.sort_values("match_count", ascending=False).iterrows():
                    print(
                        f"   {row.symbol:8} → {row.match_count:3} matches "
                        f"| Avg Return: +{row.avg_return_pct:5.1f}% "
                        f"| Best Match: {row.best_historical_match:6} (dist {row.dtw_distance:.4f}) "
                        f"| ended {row.days_since_pattern_end} days ago"
                    )
            else:
                print("   No live explosive breakouts detected in the recent window.")
        except Exception as e:
            # Table/Function might not exist yet in first run
            pass
            
        print("═"*80 + "\n")



def print_banner():
    C = "\033[96m"  # Cyan (Neon Blue)
    G = "\033[92m"  # Green (Matrix Green)
    Y = "\033[93m"  # Yellow (Warning/Gold)
    R = "\033[91m"  # Red (Error/Alert)
    M = "\033[95m"  # Magenta (Purple/Neon)
    B = "\033[94m"  # Blue (Bright Blue)
    W = "\033[97m"  # White (Bright)
    D = "\033[90m"  # Dark Grey (Subtle text/comments)
    PURPLE = "\033[38;5;54m"  # The "Rich Purple" (Standard Deep Purple)
    DEEP_PURPLE = "\033[38;5;53m"  # The "Deep Indigo" (Darker, blue-leaning)
    VIOLET = "\033[38;5;55m"  # The "Vibrant Violet" (Lighter than the others, still true purple
    PROFIT = "\033[38;5;118m"  # The "Profit" Green (Vibrant, like a stock ticker UP)
    EMERALD = "\033[38;5;46m"  # The "Emerald" Green (Deeper, expensive looking)
    MINT = "\033[38;5;48m"  # The "Mint" Green (Modern, like Robinhood/TradingView)
    FOREST = "\033[38;5;34m"  # The "Forest" Green (Darker, good for backgrounds)
    RESET = "\033[0m"  # Reset

    print(
        f"""{FOREST}
    ██████╗  █████╗ ████████╗████████╗███████╗██████╗ ███╗   ██╗
    ██╔══██╗██╔══██╗╚══██╔══╝╚══██╔══╝██╔════╝██╔══██╗████╗  ██║
    ██████╔╝███████║   ██║      ██║   █████╗  ██████╔╝██╔██╗ ██║
    ██╔═══╝ ██╔══██║   ██║      ██║   ██╔══╝  ██╔══██╗██║╚██╗██║
    ██║     ██║  ██║   ██║      ██║   ███████╗██║  ██║██║ ╚████║
    ╚═╝     ╚═╝  ╚═╝   ╚═╝      ╚═╝   ╚══════╝╚═╝  ╚═╝╚═╝  ╚═══╝{FOREST}
    ██╗  ██╗██╗   ██╗███╗   ██╗████████╗███████╗██████╗
    ██║  ██║██║   ██║████╗  ██║╚══██╔══╝██╔════╝██╔══██╗
    ███████║██║   ██║██╔██╗ ██║   ██║   █████╗  ██████╔╝
    ██╔══██║██║   ██║██║╚██╗██║   ██║   ██╔══╝  ██╔══██╗
    ██║  ██║╚██████╔╝██║ ╚████║   ██║   ███████╗██║  ██║
    ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═══╝   ╚═╝   ╚══════╝╚═╝  ╚═╝{RESET}
    """
    )
    print(f"    {D}QUANTITATIVE SURVEILLANCE ENGINE v2.0{RESET}")
    print(f"    {D}-------------------------------------{RESET}")
    print(
        f"    {W}SYSTEM:{RESET} {G}ONLINE{RESET}  |  {W}TARGET:{RESET} {C}EXPLOSIVE BREAKOUTS{RESET}\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Motif Pattern Recognition Engine")
    parser.add_argument(
        "--start_date",
        type=str,
        default="2010-01-01",
        help="Start date for data fetching (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--min_pattern_gains",
        type=float,
        default=0.35,
        help="Minimum pattern gains threshold",
    )
    parser.add_argument(
        "--max_pattern_gains",
        type=float,
        default=3.0,
        help="Maximum pattern gains threshold",
    )
    parser.add_argument(
        "--break_out_gains", type=float, default=0.35, help="Breakout gains threshold"
    )

    parser.add_argument(
        "--stock_limit",
        type=int,
        default=5000,
        help="Limit on number of stocks to process",
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        type=int,
        default=[30, 45, 60, 75, 90],
        help="List of window sizes for subsequences",
    )
    parser.add_argument(
        "--motif_file",
        type=str,
        default=None,
        help="Path to pickle file containing motifs for simulation",
    )
    parser.add_argument(
        "--process_date",
        type=str,
        default=None,
        help="Date to process motifs for (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=20,
        help="Number of days to look back for live breakouts",
    )
    parser.add_argument(
        "--min_match_count",
        type=int,
        default=5,
        help="Minimum number of historical matches for a live breakout",
    )
    parser.add_argument(
        "--distance_threshold",
        type=float,
        default=0.31,
        help="Max DTW distance for a valid match (lower is stricter)",
    )
    parser.add_argument(
        "--include_banner",
        action="store_true",
        dest="include_banner",
        default=True,
        help="Prints banner for CLI application running",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        default=False,
        help="Run in Validation Mode: Checks provided motifs against FULL history (including losers) to fix survivorship bias.",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        default=False,
        help="Run in DEV Mode: Uses 'dev' schema in database to avoid messing up production.",
    )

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
    engine.run_scan()
