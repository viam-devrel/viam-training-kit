"""Cloud Storage from inside a Viam training job, whose buckets are mounted at /gcs."""

from __future__ import annotations

import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)
# Transfer-manager threads. A process pool hung on Viam, likely from forking after av, torch and
# google-auth had started threads.
DOWNLOAD_WORKERS = 24
DOWNLOAD_BATCH = 1000


def bucket_from_mount(path: str | Path) -> str:
    """/gcs/<bucket>/... or gs://<bucket>/... -> <bucket>. The output directory's bucket is the org's training bucket."""
    return str(path).removeprefix("gs://").removeprefix("/gcs/").split("/", 1)[0]


def client():
    """A storage client on the job's default credentials."""
    from google.cloud import storage

    try:
        return storage.Client()
    except OSError:  # no project in the environment; object reads and writes don't need one
        return storage.Client(project="unused")


def download_images(paths: list[str], dest: Path) -> list[str]:
    """Copy /gcs/<bucket>/<object> files to dest; returns the local paths in the same order.

    Reading through the /gcs mount costs a network round trip per file, which took hours for 70k images.
    """
    from google.cloud.storage import transfer_manager

    gcs = client()
    logger.info("Copying %d files from /gcs as %s", len(paths), type(gcs._credentials).__name__)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    local = [str(dest / f"{i:07d}{Path(p).suffix}") for i, p in enumerate(paths)]
    if not paths:
        return local
    # One download without retries first: an auth or permission problem otherwise hides behind
    # per-file retries until a whole batch finishes, which can take an hour.
    _, _, bucket, name = paths[0].split("/", 3)
    gcs.bucket(bucket).blob(name).download_to_filename(local[0], timeout=30, retry=None)
    buckets = {}
    start = time.monotonic()
    for k in range(0, len(paths), DOWNLOAD_BATCH):
        pairs = []
        for src, dst in zip(paths[k:k + DOWNLOAD_BATCH], local[k:k + DOWNLOAD_BATCH]):
            _, _, bucket, name = src.split("/", 3)
            if bucket not in buckets:
                buckets[bucket] = gcs.bucket(bucket)
            pairs.append((buckets[bucket].blob(name), dst))
        transfer_manager.download_many(
            pairs, max_workers=DOWNLOAD_WORKERS, worker_type=transfer_manager.THREAD, raise_exception=True
        )
        logger.info("Copied %d/%d files in %ds", k + len(pairs), len(paths), time.monotonic() - start)
    return local
