import redis
import time
from tqdm import tqdm
import json
from datetime import datetime
from typing import Optional, Dict, Any


class JobTracker:
    """
    A reusable class for tracking batch job status and progress in Redis.
    Uses two hash keys per job: <job_name>:current and <job_name>:last
    On finish, atomically renames current to last (overwriting old last).
    """

    def __init__(self, redis_client: Optional[redis.Redis], job_name: str):
        if redis_client is None:
            # Create Redis client from env vars or defaults
            import os
            from dotenv import load_dotenv
            load_dotenv()

            host = os.environ.get("REDIS_HOST", "localhost")
            port = int(os.environ.get("REDIS_PORT", 6379))
            self.r = redis.Redis(
                host=host,
                port=port,
                decode_responses=True,
                socket_timeout=10,
            )
        else:
            self.r = redis_client

        self.job_name = job_name
        self.current_key = f"{job_name}:current"
        self.last_key = f"{job_name}:last"

        # Ping Redis to check connection
        try:
            self.r.ping()
        except Exception as e:
            error_msg = f"Redis ping failed: {e}"
            print(error_msg)
            # Import logger here to avoid circular import
            from logger.logger import logger
            import sys

            logger.error(error_msg)
            sys.exit(1)

        # Initialize current run if not exists
        if not self.r.exists(self.current_key):
            self._init_current_run()

    def start(self):
        """Mark the job as started (changes status from ready to running)"""
        self.reset()
        self._init_current_run()
        self.update_status("running", "Job started")

    def _init_current_run(self):
        start_time = datetime.utcnow().isoformat()
        data = {
            "name": self.job_name,
            "status": "ready",
            "start_time": start_time,
            "processed_records": 0,
            "total_records": 0,  # Set this if known upfront
            "progress": 0.0,  # 0-100 float
            "runtime_seconds": 0.0,
            "message": "Job initialized",
        }
        self.r.hset(self.current_key, mapping=data)

    def update_status(self, status: str, message: Optional[str] = None):
        """Update status (e.g., 'running', 'completed', 'failed')"""
        updates = {"status": status}
        if message:
            updates["message"] = message
        self.r.hset(self.current_key, mapping=updates)

    def set_phase(self, phase: str, description: str):
        """Update the current phase of the job (e.g., '1/3', 'Get Nasdaq Symbols')"""
        message = f"{phase} - {description}"
        self.update_status("running", message)

    def reset(self):
        """Reset the current job data (useful for restarting)"""
        self.r.delete(self.current_key)

    def reset_processed(self):
        """Reset processed_records counter (useful for multi-phase jobs)"""
        self.r.hset(self.current_key, "processed_records", 0)
        self._refresh_progress()

    def set_total_records(self, total: int):
        """Set total if known (useful for accurate % progress)"""
        self.r.hset(self.current_key, "total_records", total)

    def increment_processed(self, increment: int = 1):
        """Increment processed records and update progress/runtime"""
        self.r.hincrby(self.current_key, "processed_records", increment)
        self._refresh_progress()

    def _refresh_progress(self):
        """Update runtime and progress %"""
        pipe = self.r.pipeline()
        pipe.hget(self.current_key, "start_time")
        pipe.hget(self.current_key, "processed_records")
        pipe.hget(self.current_key, "total_records")
        start_time_str, processed_str, total_str = pipe.execute()

        if start_time_str:
            try:
                start_time = datetime.fromisoformat(start_time_str)
            except ValueError:
                # Fallback if format is weird
                start_time = datetime.utcnow()
        else:
            # Fallback if missing
            start_time = datetime.utcnow()

        runtime = (datetime.utcnow() - start_time).total_seconds()

        processed = int(processed_str or 0)
        total = int(total_str or 0)
        progress = (processed / total * 100) if total > 0 else 0.0

        self.r.hset(
            self.current_key,
            mapping={
                "runtime_seconds": round(runtime, 2),
                "progress": round(progress, 2),
            },
        )

    def finish(self, success: bool = True):
        """Mark job as completed/failed and switch current -> last"""
        status = "completed" if success else "failed"
        message = "Job completed successfully" if success else "Job failed"
        self.update_status(status, message)
        try:
            self._refresh_progress()
            if success:
                # Ensure progress is 100% on completion
                total = self.r.hget(self.current_key, "total_records")
                if total:
                    self.r.hset(self.current_key, "processed_records", total)
                    self._refresh_progress()
        except Exception:
            pass  # If refresh fails, still move to last

        # Atomically rename current to last (overwrites old last)
        self.r.rename(self.current_key, self.last_key)

        # Note: No new current created - it will be created when next job starts

    def get_status(self, run_type: str = "current") -> Dict[str, Any]:
        """Get full status hash for current or last run"""
        key = self.current_key if run_type == "current" else self.last_key
        data = self.r.hgetall(key)
        return data

    def get_tqdm(
        self,
        iterable=None,
        total: Optional[int] = None,
        desc: Optional[str] = None,
        **tqdm_kwargs,
    ) -> tqdm:
        """
        Return a tqdm progress bar that syncs progress to Redis.
        Call pbar.update(n) as usual in your loop.
        """
        if total is not None:
            self.set_total_records(total)

        if desc is None:
            desc = self.job_name

        pbar = tqdm(iterable, total=total, desc=desc, unit="rec", **tqdm_kwargs)

        # Override update to also sync to Redis
        original_update = pbar.update

        def synced_update(n: int = 1):
            original_update(n)
            self.increment_processed(increment=n)

        pbar.update = synced_update
        pbar.tracker = self  # Optional reference

        return pbar
