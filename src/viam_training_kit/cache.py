"""Build a converted dataset once per sweep: a content-keyed cache in the org's training bucket.

Concurrent jobs with the same key build it once. The first to create _LOCK (generation-0 precondition)
builds and uploads, then writes _COMPLETE last; the others wait for _COMPLETE.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pyarrow.parquet as pq
from google.api_core.exceptions import NotFound, PreconditionFailed

logger = logging.getLogger(__name__)
COMPLETE, LOCK = "_COMPLETE", "_LOCK"


def table_digest(path: Path) -> str:
    """sha256 of a Parquet file's rows, independent of row order: jobs get the same rows in different orders."""
    rows = sorted(json.dumps(r, sort_keys=True, default=str) for r in pq.read_table(path).to_pylist())
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def cache_key(parquets: list[Path], settings: dict) -> str:
    """Key over the inputs' rows plus every setting that changes the output (include the converter version)."""
    parts = [table_digest(Path(p)) for p in parquets] + [json.dumps(settings, sort_keys=True, default=str)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:32]


def _take_lock(lock, job_id: str, stale_s: float) -> bool:
    try:
        lock.upload_from_string(job_id, if_generation_match=0)
        return True
    except PreconditionFailed:
        pass
    try:
        lock.reload()
        holder = lock.download_as_text()
    except NotFound:
        return False  # released between our calls; the next poll retries
    age = (datetime.now(timezone.utc) - lock.time_created).total_seconds()
    if holder != job_id and age < stale_s:
        return False
    # Vertex restarts a crashed script under the same job ID: that run's own lock is abandoned too.
    logger.warning("Taking over a %ds-old lock held by %s", age, holder)
    try:
        lock.delete(if_generation_match=lock.generation)
        lock.upload_from_string(job_id, if_generation_match=0)
        return True
    except (PreconditionFailed, NotFound):
        return False


@contextmanager
def _heartbeat(lock, job_id: str, every_s: float):
    """Rewrite the lock while building, so a build longer than stale_s isn't mistaken for a dead one."""
    stop = threading.Event()

    def beat():
        while not stop.wait(every_s):
            try:  # a new generation also resets time_created, which waiting jobs read as the lock's age
                lock.upload_from_string(job_id, if_generation_match=lock.generation)
            except (PreconditionFailed, NotFound):
                logger.warning("Lost the cache lock to another job; this build won't be the only one")
                return

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _upload(bucket, prefix: str, root: Path) -> list[str]:
    names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    for name in names:  # ponytail: one file at a time; transfer_manager.upload_many if datasets have many files
        bucket.blob(f"{prefix}/{name}").upload_from_filename(str(root / name))
    return names


def _download(bucket, prefix: str, dest: Path, names: list[str]) -> None:
    for name in names:
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        bucket.blob(f"{prefix}/{name}").download_to_filename(str(dest / name))


def fetch_or_build(bucket, prefix: str, dest: Path, build: Callable[[Path], None], *, job_id: str | None = None,
                   wait_s: float = 900, stale_s: float = 600, poll_s: float = 5) -> str:
    """Fill dest from <prefix>/ in bucket, or build it there. Returns "hit", "built" or "local" (built, unpublished).

    bucket: a google.cloud.storage Bucket, e.g. gcs.client().bucket(gcs.bucket_from_mount(output_dir)).
    wait_s should cover a full build: it is how long a job waits for another job's build before doing its own.
    stale_s is how long a lock may go unrefreshed before it counts as abandoned; the builder refreshes it
    every stale_s / 3, so builds may take longer than stale_s.
    """
    job_id = job_id or os.environ.get("CLOUD_ML_JOB_ID") or f"pid-{os.getpid()}"
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    done, lock = bucket.blob(f"{prefix}/{COMPLETE}"), bucket.blob(f"{prefix}/{LOCK}")

    def hit() -> bool:
        try:
            names = json.loads(done.download_as_text())["files"]
        except NotFound:
            return False
        _download(bucket, prefix, dest, names)
        logger.info("Cache hit: %s", prefix)
        return True

    def build_and_publish() -> str:
        with _heartbeat(lock, job_id, stale_s / 3):
            build(dest)
            names = _upload(bucket, prefix, dest)
        done.upload_from_string(json.dumps({"files": names, "job": job_id}))  # last: marks the upload whole
        logger.info("Built and published %d files to %s", len(names), prefix)
        return "built"

    if hit():
        return "hit"
    if _take_lock(lock, job_id, stale_s):
        return build_and_publish()
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        time.sleep(poll_s)
        if hit():
            return "hit"
        if _take_lock(lock, job_id, stale_s):
            return build_and_publish()
    logger.warning("No cached dataset after %ds; building locally without publishing", wait_s)
    build(dest)
    return "local"
