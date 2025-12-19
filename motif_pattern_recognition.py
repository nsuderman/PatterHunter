import os

os.environ["RAY_enable_autoscaler"] = "1"
os.environ["RAY_ENABLE_AUTOSCHEDULER_V2"] = "1"
os.environ["RAY_max_concurrency"] = "12"
os.environ["RAY_autoscaler_idle_timeout_minutes"] = "2"
os.environ["RAY_TASK_RESOURCE_WEIGHTING"] = "1.0"  # ← NEW: gives more work to big GPUs
os.environ["RAY_GPU_RESOURCE_WEIGHTING"] = "1.0"  # ← NEW: same for GPUs
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
os.environ["RAY_LOG_TO_STDERR"] = "0"

import gc
import io
import csv
from datetime import datetime as dt
from typing import List, Literal
from collections import defaultdict
import ray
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

from logger.logger import logger
from utilities.redis_job_tracker import JobTracker

warnings.filterwarnings("ignore")

# Check if Ray is running
try:
    ray.init()
    print("Ray initialized successfully")
    logger.info("Ray initialized successfully")
except Exception as e:
    print(f"Ray is not running or failed to initialize: {e}")
    logger.error(f"Ray is not running or failed to initialize: {e}")
    sys.exit(1)
logging.getLogger("ray.autoscaler").setLevel(logging.ERROR)
logging.getLogger("ray").setLevel(logging.ERROR)
logging.getLogger("ray.worker").setLevel(logging.ERROR)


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
    """
    log_prices = safe_log_prices(prices)
    returns = np.diff(log_prices)  # daily log returns

    strong_subs = []
    for sub in subs:
        start_idx = sub["start_idx"]
        m = sub["m"]
        end_idx = start_idx + m - 1

        if end_idx + 1 >= len(returns):
            continue

        # Forward 30-day return after the pattern
        future_ret = np.sum(returns[end_idx + 1 : end_idx + gain_days + 1])
        gain = np.exp(future_ret) - 1

        if min_pattern_gains <= gain <= max_pattern_gains:
            sub["future_30d_gain"] = gain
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
        q_meta = query_meta_tensor[query_indices.cpu()].to(device)
        q_sym = q_meta[:, 0].unsqueeze(1)
        q_len = q_meta[:, 1].unsqueeze(1)
        q_start = q_meta[:, 2].unsqueeze(1)

    for i in range(0, N, chunk_size):
        cand_chunk = candidate_batch[i : i + chunk_size].to(device)

        with autocast(device_type="cuda"):
            dots = torch.matmul(query_batch, cand_chunk.T)
            # Normalized z-score distance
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


class AllSubsequencesDataset(Dataset):
    def __init__(self, all_subs, common_len=100):
        # all_subs is a list of dicts with 'data' (numpy array)
        # We assume 'data' is already rescaled to common_len if we want true cross-scale matching
        # Or we rescale here.

        self.common_len = common_len

        # Extract data into a tensor
        # We assume data is already z-normalized

        # Pre-allocate memory for efficiency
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

        # Create tensor from pre-allocated numpy array (zero-copy if possible)
        self.data = torch.from_numpy(self.data_np)

        # Create meta tensors for GPU masking
        # Map symbols to integers
        unique_syms = sorted(list(set(m[0] for m in self.meta)))
        sym_map = {s: i for i, s in enumerate(unique_syms)}

        meta_list = []
        for m in self.meta:
            sym_id = sym_map[m[0]]
            # m[1] is window length, m[2] is start_idx
            meta_list.append([sym_id, m[1], m[2]])

        self.meta_tensor = torch.tensor(meta_list, dtype=torch.long)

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
    ):
        self.start_date = start_date
        self.min_pattern_gains = min_pattern_gains
        self.max_pattern_gains = max_pattern_gains
        self.break_out_gains = break_out_gains
        self.stock_limit = stock_limit
        self.windows = windows
        self.motif_file = motif_file
        self.process_date = process_date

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
        self._conn_string = CONN_STRING = (
            f"postgresql://{os.environ.get('DB_USER')}:{os.environ.get('DB_PASSWORD')}@{os.environ.get('DB_HOST')}/{os.environ.get('DB_NAME', 'stock')}"
        )
        self._engine = engine = create_engine(
            self._conn_string,
            connect_args={
                "options": f"-c search_path={os.environ.get('DB_SCHEMA', 'stock')}"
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
            if self.motif_file:
                if not os.path.exists(self.motif_file):
                    msg = f"Error: Motif file '{self.motif_file}' not found. Cannot run simulation."
                    print(msg)
                    logger.error(msg)
                    self.tracker.set_phase("Scan", msg)
                    self.tracker.finish(success=False)
                    return

                print(f"Running simulation using motifs from {self.motif_file}...")
                logger.info(
                    f"Running simulation using motifs from {self.motif_file}..."
                )
                self.tracker.set_phase(
                    "Scan", f"Running simulation using motifs from {self.motif_file}..."
                )
                self.load_motifs(self.motif_file)
                results = self.process_motifs(process_date=self.process_date)
                self.tracker.finish(success=True)
                return results

            self.tracker.set_phase("1/4", "Initializing DB and Ray")
            self.init_db()
            self.ray_status = self.ray_connect()

            self.tracker.set_phase("2/4", "Fetching Symbols and Prices")
            self.symbols = self.get_large_cap_symbols()
            self.run_distributed_motif_search()

            self.tracker.set_phase("3/4", "Processing Motifs")
            results = self.process_motifs()

            self.tracker.set_phase("4/4", "Scan Complete")
            self.tracker.finish(success=True)
            return results
        except Exception as e:
            logger.error(f"Scan failed: {e}")
            self.tracker.finish(success=False)
            raise

    # ————————————————————— Utilities —————————————————————
    def ray_connect(self) -> dict:
        ray_dict = {
            "ray_is_available": None,
            "available_gpus": None,
            "available_cpus": None,
            "full_resources": None,
        }

        try:
            if ray.is_initialized():
                pass
            else:
                ray.init(
                    address="auto",
                    ignore_reinit_error=True,
                    logging_level=logging.WARNING,
                    runtime_env={
                        "working_dir": os.path.dirname(os.path.abspath(__file__)),
                        "excludes": [
                            ".venv/",
                            ".git/",
                            "__pycache__/",
                            "logs/",
                            "*.log",
                            "*.log.*",
                            "motifs.pkl",
                        ],
                    },
                )

            # Success → get real resources
            resources = ray.cluster_resources()
            ray_dict["ray_is_available"] = True
            ray_dict["available_gpus"] = int(resources.get("GPU", 0))
            ray_dict["available_cpus"] = int(resources.get("CPU", 0))
            ray_dict["full_resources"] = resources

            # Extract GPU names (keys that start with 'rtx', 'gtx', 'a', 'h', 'v', 't' followed by numbers, or just exclude standard keys)
            # Heuristic: keys that are not standard Ray resources
            standard_keys = {
                "CPU",
                "GPU",
                "memory",
                "object_store_memory",
                "node",
                "accelerator_type",
            }
            gpu_names = [
                k
                for k in resources.keys()
                if k not in standard_keys
                and not k.startswith("node:")
                and not k.startswith("accelerator_type:")
            ]
            gpu_str = ", ".join(gpu_names)

            print(
                f"✓ Confirmed: Using Ray cluster for distributed processing! [{gpu_str}]"
            )
            logger.info(
                f"✓ Confirmed: Using Ray cluster for distributed processing! [{gpu_str}]"
            )
            self.tracker.set_phase(
                "Scan",
                f"✓ Confirmed: Using Ray cluster for distributed processing! [{gpu_str}]",
            )
            return ray_dict
        except Exception as e:
            print(e)
            logger.error(str(e))
            self.tracker.set_phase("1/4", str(e))
            return ray_dict

    def init_db(self):
        print("Ensuring database tables exist...")
        logger.info("Ensuring database tables exist...")
        self.tracker.set_phase("1/4", "Ensuring database tables exist...")
        with self._engine.begin() as conn:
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

    def run_distributed_motif_search(
        self,
        ray_data=None,
    ):
        engine = create_engine(
            self._conn_string, pool_size=5, max_overflow=10, pool_recycle=3600
        )

        symbols = [s for s in self.symbols if s != "GOOG"]

        print("Fetching prices for all stocks...")
        logger.info("Fetching prices for all stocks...")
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
            logger.info("No valid price data found.")
            self.tracker.set_phase("2/4", "No valid price data found.")
            return []

        print(f"Fetched prices for {len(prices_dict)} stocks")
        logger.info(f"Fetched prices for {len(prices_dict)} stocks")
        self.tracker.set_phase("2/4", f"Fetched prices for {len(prices_dict)} stocks")

        def stream_all_subsequences(prices_dict):
            self.tracker.set_phase("2/4", "Extracting Subsequences")
            self.tracker.reset_processed()
            with self.tracker.get_tqdm(
                total=len(prices_dict), desc="Stocks → Subs"
            ) as pbar:
                is_cpu = (
                    ray_data is None
                    or ray_data.get("run_mode", "cpu") == "cpu"
                    or ray_data.get("available_cpus", 0) < 1
                )

                stock_futures = {}
                for sym in prices_dict:
                    prices_list, dates_list = prices_dict[sym]
                    task = ray.remote(num_cpus=1)(extract_strong_moves_only)
                    stock_futures[sym] = task.remote(
                        sym,
                        prices_list,
                        dates_list,
                        self.windows,
                        self.min_pattern_gains,
                        self.max_pattern_gains,
                    )

                while stock_futures:
                    ready, _ = ray.wait(list(stock_futures.values()), num_returns=1)
                    future = ready[0]
                    sym = [k for k, v in stock_futures.items() if v == future][0]
                    del stock_futures[sym]
                    subs = ray.get(future)
                    for sub in subs:
                        yield sub
                    pbar.update(1)

        all_subs = []
        for sub in stream_all_subsequences(prices_dict):
            all_subs.append(sub)

        if not all_subs:
            return []

        # --- MEMORY OPTIMIZATION START ---
        # 1. Extract cache data immediately
        sub_cache = {
            (sub["symbol"], sub["start_idx"], sub["m"]): sub.get("future_30d_gain")
            for sub in all_subs
        }

        # 2. Create Dataset (converts list-of-dicts to compact Tensors)
        dataset = AllSubsequencesDataset(all_subs, common_len=100)

        # 3. AGGRESSIVELY FREE MEMORY
        # The list of dicts 'all_subs' and 'prices_dict' are huge (GBs of overhead).
        # We only need 'dataset' (Tensors) and 'sub_cache' (Dict) now.
        del all_subs
        del prices_dict
        import gc

        gc.collect()
        print("   Memory cleanup: Freed raw subsequence lists.")
        logger.info("   Memory cleanup: Freed raw subsequence lists.")
        self.tracker.set_phase(
            "Scan", "   Memory cleanup: Freed raw subsequence lists."
        )
        # --- MEMORY OPTIMIZATION END ---

        loader = DataLoader(dataset, batch_size=2048, shuffle=False, num_workers=0)

        # 4. Use Zero-Copy for Ray Object Store
        # dataset.data is a CPU tensor backed by self.data_np.
        # We put the numpy array directly.
        data_ref = ray.put(dataset.data_np)
        # We DO NOT put 'meta' (list of tuples) or 'sub_cache' (dict) to Ray anymore.
        # This saves massive memory and serialization overhead.
        # We only put the integer meta tensor for masking.
        meta_tensor_ref = ray.put(dataset.meta_tensor.numpy())

        # --- MEMORY OPTIMIZATION START ---
        # We no longer need the Torch tensors in the driver process.
        # We only need dataset.data_np (numpy) and dataset.meta (list) for result reconstruction.
        del dataset.data
        del dataset.meta_tensor
        gc.collect()
        print("   Memory cleanup: Freed driver tensors.")
        logger.info("   Memory cleanup: Freed driver tensors.")
        self.tracker.set_phase("2/4", "   Memory cleanup: Freed driver tensors.")
        # --- MEMORY OPTIMIZATION END ---

        total = len(dataset.data_np)

        def estimate_max_batch_size(total_subs, vram_mb=8000):
            """
            Estimate max batch size to fit in VRAM.
            Accounts for: full dataset (total_subs * 100 * 4 bytes), overhead (500MB),
            and dist matrix (batch_size * chunk_size * 4 bytes, chunk_size=16384).
            """
            chunk_size = 16384
            full_data_mb = total_subs * 100 * 4 / 1e6  # float32
            overhead_mb = 500
            available_mb = vram_mb - overhead_mb - full_data_mb
            if available_mb <= 0 or total_subs == 0:
                return 1000
            max_batch = available_mb * 1e6 / (chunk_size * 4)
            return max(1, int(max_batch))

        # 1. Extrapolate based on dataset size
        # Target ~5,000 items per batch to keep (batch_size * 16384) matrix memory safe
        # 5000 * 16384 * 8 bytes (int64) = ~650MB per mask matrix
        target_items_per_batch = 5000
        n_batches = int(total / target_items_per_batch)

        # 2. Clamp between 10 and 300
        n_batches = max(10, min(n_batches, 300))

        # 3. Safety Check: Ensure we don't OOM on 8GB cards
        # Calculate max safe batch size considering full dataset overhead
        full_data_mb = total * 100 * 4 / 1e6
        overhead_mb = 500
        available_for_batch = 7500 - full_data_mb - overhead_mb  # Target 7.5GB

        if available_for_batch > 0:
            chunk_size = 16384
            # Assume ~32 bytes per interaction (dists float32 + time_diff int64 + masks + overhead)
            bytes_per_interaction = 32
            max_safe_batch = int(
                available_for_batch * 1e6 / (chunk_size * bytes_per_interaction)
            )

            # If current n_batches results in unsafe batch_size, increase n_batches
            current_batch_size = total // n_batches
            if current_batch_size > max_safe_batch:
                n_batches = int(total / max_safe_batch) + 1
                print(
                    f"   Notice: Increased batches to {n_batches} to prevent VRAM OOM (Batch size: {total // n_batches})"
                )
                logger.info(
                    f"   Notice: Increased batches to {n_batches} to prevent VRAM OOM (Batch size: {total // n_batches})"
                )
                self.tracker.set_phase(
                    "Scan",
                    f"   Notice: Increased batches to {n_batches} to prevent VRAM OOM (Batch size: {total // n_batches})",
                )

        batch_size = (total + n_batches - 1) // n_batches
        batch_ranges = [
            (i, min(i + batch_size, total)) for i in range(0, total, batch_size)
        ]

        # Removed the nested run_gpu_chunk definition from here to avoid closure issues
        # It is now defined inside the 'ray' block below with proper arguments

        print(f"Launching motif search ...")
        logger.info(f"Launching motif search ...")
        self.tracker.set_phase("2/4", "Launching motif search")

        motifs = []

        @ray.remote(num_gpus=1)
        def run_one_small_batch(start: int, end: int, distance_threshold: float = 0.35):
            # Reconstruct tensors - Keep full data on CPU to save GPU memory
            data_numpy = ray.get(data_ref)
            full_data_cpu = torch.tensor(data_numpy)  # On CPU

            meta_tensor_numpy = ray.get(meta_tensor_ref)
            full_meta_tensor = torch.tensor(meta_tensor_numpy, device="cuda")

            torch.cuda.empty_cache()

            queries = full_data_cpu[start:end].cuda()  # Move queries to GPU
            indices = torch.arange(start, end, device="cuda")

            if len(queries) == 0:
                return []

            # Radius search for ALL matches
            q_indices, m_indices, dists = compute_batch_matches_radius(
                queries,
                full_data_cpu,
                indices,
                0,
                query_meta_tensor=full_meta_tensor,
                cand_meta_tensor=full_meta_tensor,
                threshold=distance_threshold,  # Reduced from 0.45 to limit noise
            )

            # Return raw indices and distances (minimal payload)
            # We filter trivial matches using TENSORS here to avoid sending metadata

            # Filter trivial matches (same stock, overlapping time)
            # meta_tensor columns: [sym_id, window, start_idx]
            if len(q_indices) > 0:
                q_meta = full_meta_tensor[q_indices]
                m_meta = full_meta_tensor[m_indices]

                # Check 1: Same Symbol
                same_sym = q_meta[:, 0] == m_meta[:, 0]

                # Check 2: Overlapping Time
                # time_diff = abs(q_start - m_start)
                time_diff = torch.abs(q_meta[:, 2] - m_meta[:, 2])
                # overlap threshold = max(q_window, m_window) // 2
                max_window = torch.max(q_meta[:, 1], m_meta[:, 1])
                overlap = time_diff < (max_window // 2)

                # Exclusion mask
                exclude = same_sym & overlap

                # Keep only valid
                valid = ~exclude

                q_indices = q_indices[valid]
                m_indices = m_indices[valid]
                dists = dists[valid]

            return q_indices.cpu().numpy(), m_indices.cpu().numpy(), dists.cpu().numpy()

        futures = [
            run_one_small_batch.remote(start, end) for start, end in batch_ranges
        ]

        print(f"   Running {len(futures)} batches with live progress & accurate ETA...")
        logger.info(
            f"   Running {len(futures)} batches with live progress & accurate ETA..."
        )
        self.tracker.set_phase(
            "2/4",
            f"Running {len(futures)} GPU batches",
        )
        self.tracker.reset_processed()
        all_motifs = []

        # THIS IS THE MAGIC — live updates every time a batch finishes
        with self.tracker.get_tqdm(
            total=len(futures),
            desc="GPU Batches",
            bar_format="{l_bar}{bar} | {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
        ) as pbar:
            remaining = len(futures)
            while remaining > 0:
                # Wait for AT LEAST one batch to finish (timeout = 5 sec so we update often)
                done, futures = ray.wait(futures, num_returns=1, timeout=5.0)

                if done:  # at least one finished
                    # Result is tuple of numpy arrays (q_indices, m_indices, dists)
                    q_idxs, m_idxs, d_vals = ray.get(done[0])

                    # Reconstruct result dicts in Driver (Main Process)
                    # This uses the driver's 'dataset.meta' and 'sub_cache'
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
                            }
                        )

                    all_motifs.extend(batch_results)
                    pbar.update(1)
                    remaining -= 1
                else:
                    # No batch finished in 5 sec → just refresh the bar so ETA stays accurate
                    pbar.refresh()

        # --- MEMORY OPTIMIZATION START ---
        # We are done with the dataset and cache.
        del dataset
        del sub_cache
        gc.collect()
        print("   Memory cleanup: Freed dataset and cache.")
        logger.info("   Memory cleanup: Freed dataset and cache.")
        self.tracker.set_phase("2/4", "   Memory cleanup: Freed dataset and cache.")
        # --- MEMORY OPTIMIZATION END ---

        print(f"   Found {len(all_motifs):,} high-quality explosive motifs!")
        logger.info(f"   Found {len(all_motifs):,} high-quality explosive motifs!")
        self.tracker.set_phase(
            "Scan", f"   Found {len(all_motifs):,} high-quality explosive motifs!"
        )
        self.motifs = all_motifs

        # Auto-save motifs for later re-processing
        self.save_motifs("motifs.pkl")

        return all_motifs

    def fast_to_sql(self, df, table_name):
        """
        Writes DataFrame to Postgres using COPY protocol (10x faster than to_sql).
        """
        # Create a connection
        raw_conn = self._engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                output = io.StringIO()
                df.to_csv(output, sep="\t", header=False, index=False)
                output.seek(0)

                # Construct columns string
                cols = ", ".join([f'"{c}"' for c in df.columns])

                # Use copy_expert for maximum flexibility
                sql = f"COPY {table_name} ({cols}) FROM STDIN WITH (FORMAT CSV, DELIMITER '\t', NULL '')"
                cur.copy_expert(sql, output)
            raw_conn.commit()
        except Exception as e:
            print(f"Error in fast_to_sql: {e}")
            logger.error(f"Error in fast_to_sql: {e}")
            self.tracker.set_phase("3/4", f"Error in fast_to_sql: {e}")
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
        if not self.motifs:
            print("No motifs found.")
            logger.info("No motifs found.")
            self.tracker.set_phase("3/4", "No motifs found.")
            return

        # If a specific date is passed, we assume this is a re-run/simulation.
        # In that case, we DO NOT clear motifs (so we can run again) and DO NOT save historicals (to avoid dupes).
        is_simulation = process_date is not None
        clear_motifs = not is_simulation
        save_historical = not is_simulation

        print(f"Processing {len(self.motifs):,} raw matches...")
        logger.info(f"Processing {len(self.motifs):,} raw matches...")
        self.tracker.set_phase(
            "Scan", f"Processing {len(self.motifs):,} raw matches..."
        )
        print("   Converting to DataFrame for vectorized processing...")
        logger.info("   Converting to DataFrame for vectorized processing...")
        self.tracker.set_phase(
            "Scan", "   Converting to DataFrame for vectorized processing..."
        )

        # Optimize memory: Convert to DF and delete list immediately
        df = pd.DataFrame(self.motifs)
        if clear_motifs:
            self.motifs = None
            gc.collect()

        # FIX: Rename distance to dtw_distance if needed
        if "distance" in df.columns:
            df.rename(columns={"distance": "dtw_distance"}, inplace=True)

        print("   Calculating dates and filters...")
        logger.info("   Calculating dates and filters...")
        self.tracker.set_phase("3/4", "   Calculating dates and filters...")
        if process_date:
            today = pd.Timestamp(process_date)
            print(f"   Using process_date: {today.date()} (Simulation Mode)")
            logger.info(f"   Using process_date: {today.date()} (Simulation Mode)")
            self.tracker.set_phase(
                "Scan", f"   Using process_date: {today.date()} (Simulation Mode)"
            )
        else:
            today = pd.Timestamp(dt.now().date())

        # Convert dates to datetime
        df["end_date_a"] = pd.to_datetime(df["end_date_a"])
        df["end_date_b"] = pd.to_datetime(df["end_date_b"])

        # Calculate days old
        df["days_a_old"] = (today - df["end_date_a"]).dt.days
        df["days_b_old"] = (today - df["end_date_b"]).dt.days

        # Identify Live
        # Must be within window AND in the past (days_old >= 0) relative to process_date
        df["is_live_a"] = (df["days_a_old"] <= current_window) & (df["days_a_old"] >= 0)
        df["is_live_b"] = (df["days_b_old"] <= current_window) & (df["days_b_old"] >= 0)

        bg = self.break_out_gains

        # Conditions
        # 1. Both historical gains > threshold
        cond_hist = (df["future_30d_gain_a"] >= bg) & (df["future_30d_gain_b"] >= bg)

        # 2. Live A (A is recent, B is historical gain > threshold)
        cond_live_a = (df["is_live_a"]) & (df["future_30d_gain_b"] >= bg)

        # 3. Live B (B is recent, A is historical gain > threshold)
        cond_live_b = (df["is_live_b"]) & (df["future_30d_gain_a"] >= bg)

        # Rows to save to explosive_motifs (Historical DB)
        # Any pair that forms a valid motif (either purely historical or live-historical)
        mask_save = cond_hist | cond_live_a | cond_live_b
        df_save = df[mask_save].copy()

        # Add discovered_at in CST
        cst = pytz.timezone("US/Central")
        df_save["discovered_at"] = dt.now(cst).strftime("%Y-%m-%d %H:%M:%S")

        # Rename columns to match table schema
        df_save.rename(
            columns={"window_a": "window_a_days", "window_b": "window_b_days"},
            inplace=True,
        )

        # Drop rows with NaN in key columns to ensure deduplication works
        df_save = df_save.dropna(
            subset=["symbol_a", "start_date_a", "symbol_b", "start_date_b"]
        )

        # Ensure key columns are strings for consistent deduplication
        df_save["symbol_a"] = df_save["symbol_a"].astype(str)
        df_save["start_date_a"] = df_save["start_date_a"].astype(str)
        df_save["symbol_b"] = df_save["symbol_b"].astype(str)
        df_save["start_date_b"] = df_save["start_date_b"].astype(str)

        # Generate Pattern IDs for explosive_motifs
        df_save["pattern_a_id"] = (
            df_save["symbol_a"]
            + "_"
            + df_save["end_date_a"].dt.strftime("%Y-%m-%d")
            + "_"
            + df_save["window_a_days"].astype(str)
        )
        df_save["pattern_b_id"] = (
            df_save["symbol_b"]
            + "_"
            + df_save["end_date_b"].dt.strftime("%Y-%m-%d")
            + "_"
            + df_save["window_b_days"].astype(str)
        )

        # Deduplicate bidirectional pairs (A-B vs B-A) to prevent double counting in DB
        # We create a canonical signature for each pair
        p_a = df_save["pattern_a_id"]
        p_b = df_save["pattern_b_id"]
        # Use numpy where to create a sorted pair string
        df_save["pair_sig"] = np.where(p_a < p_b, p_a + "|" + p_b, p_b + "|" + p_a)

        df_save = df_save.drop_duplicates(subset=["pair_sig"])
        df_save = df_save.drop_duplicates(
            subset=["symbol_a", "start_date_a", "symbol_b", "start_date_b"],
            keep="first",
        )
        df_save = df_save.drop_duplicates()

        # Ensure only expected columns are present
        df_save = df_save.drop(
            columns=[
                "query_meta",
                "match_meta",
                "days_a_old",
                "days_b_old",
                "is_live_a",
                "is_live_b",
                "pair_sig",
            ],
            errors="ignore",
        )

        # Always refresh explosive_motifs on full scan
        if save_historical:
            print(f"   Deduplicated records saved to database: {len(df_save)}")
            logger.info(f"   Deduplicated records saved to database: {len(df_save)}")
            self.tracker.set_phase(
                "Scan", f"   Deduplicated records saved to database: {len(df_save)}"
            )

            # Atomic refresh: Truncate and reload in a single transaction
            with self._engine.begin() as conn:
                conn.execute(text("TRUNCATE TABLE explosive_motifs"))
                print("   Table truncated for atomic refresh.")

            self.fast_to_sql(df_save, "explosive_motifs")
        else:
            print("   Skipping save to explosive_motifs (save_historical=False).")
            logger.info("   Skipping save to explosive_motifs (save_historical=False).")
            self.tracker.set_phase(
                "Scan", "   Skipping save to explosive_motifs (save_historical=False)."
            )

        # --- MEMORY OPTIMIZATION START ---
        del df_save
        gc.collect()
        print("   Memory cleanup: Freed historical DataFrames.")
        logger.info("   Memory cleanup: Freed historical DataFrames.")
        self.tracker.set_phase(
            "Scan", "   Memory cleanup: Freed historical DataFrames."
        )
        # --- MEMORY OPTIMIZATION END ---

        # Query live breakouts using the database function
        if process_date:
            target_date = pd.to_datetime(process_date).date()
        else:
            target_date = pd.Timestamp.now().date()

        query = f"SELECT * FROM stock.get_live_breakouts('{target_date}'::date)"
        df_live = pd.read_sql(query, self._engine)

        if not df_live.empty:
            print("\n" + "╔" + "═" * 80 + "╗")
            self.tracker.set_phase("3/4", "\n" + "╔" + "═" * 80 + "╗")
            print("    LIVE EXPLOSIVE BREAKOUTS DETECTED TODAY")
            self.tracker.set_phase(
                "Scan", "    LIVE EXPLOSIVE BREAKOUTS DETECTED TODAY"
            )
            print("╚" + "═" * 80 + "╝")
            self.tracker.set_phase("3/4", "╚" + "═" * 80 + "╝")
            for _, row in df_live.sort_values(
                "match_count", ascending=False
            ).iterrows():
                print(
                    f"   {row.symbol:8} → {row.match_count:3} matches "
                    f"| Avg Return: +{row.avg_return_pct:5.1f}% "
                    f"| Closest Historical Match: {row.best_historical_match:6} (dist {row.dtw_distance:.4f}) "
                    f"| ended {row.days_since_pattern_end} days ago"
                )
            print("═" * 82)
            self.tracker.set_phase("3/4", "═" * 82)
        else:
            print("   No live explosive breakouts today.")
            logger.info("   No live explosive breakouts today.")
            self.tracker.set_phase("3/4", "   No live explosive breakouts today.")

        # --- MEMORY OPTIMIZATION START ---
        # We have extracted everything we need.
        # We can now free the massive df.
        del df
        gc.collect()
        print("   Memory cleanup: Freed raw DataFrame.")
        logger.info("   Memory cleanup: Freed raw DataFrame.")
        self.tracker.set_phase("3/4", "   Memory cleanup: Freed raw DataFrame.")
        # --- MEMORY OPTIMIZATION END ---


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
        "--include_banner",
        action="store_true",
        dest="include_banner",
        default=True,
        help="Prints banner for CLI application running",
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
    )
    engine.run_scan()
