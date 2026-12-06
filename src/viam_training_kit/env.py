"""Check the job machine before spending GPU time on it."""

from __future__ import annotations

import ctypes
import glob
import io
import logging
import os
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)
SHM = Path("/dev/shm")
# auto tries these in order: lerobot and others pick NVENC whenever FFmpeg lists it, even where opening it fails.
VCODEC_CANDIDATES = ("h264_nvenc", "h264", "libsvtav1")


def small_shm(min_bytes: int = 1 << 30) -> bool:
    """True when /dev/shm is under min_bytes (Docker's default is 64 MB), which kills DataLoader workers.

    Callers should load data in the main process (num_workers=0). NCCL's buffers live in /dev/shm too,
    so this also sets NCCL_SHM_DISABLE=1 for multi-GPU runs.
    """
    total = shutil.disk_usage(SHM).total if SHM.exists() else 1 << 40  # macOS has no /dev/shm
    if total >= min_bytes:
        return False
    logger.warning("/dev/shm is only %d MiB: load data in the main process", total >> 20)
    os.environ.setdefault("NCCL_SHM_DISABLE", "1")
    return True


def choose_vcodec(requested: str = "auto") -> str:
    """Resolve "auto" to the first candidate codec that can encode a few frames here. Needs the video extra."""
    if requested != "auto":
        return requested
    import av
    import numpy as np

    for codec in VCODEC_CANDIDATES:
        try:
            with av.open(io.BytesIO(), mode="w", format="mp4") as out:
                stream = out.add_stream(codec, rate=10)
                stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
                frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
                for _ in range(3):
                    out.mux(stream.encode(frame))
                out.mux(stream.encode())
        except Exception as exc:  # any failure means "not usable here"
            logger.info("Video codec %s unusable here: %s", codec, exc)
            continue
        logger.info("Video codec: %s", codec)
        return codec
    raise SystemExit("No usable video codec among " + ", ".join(VCODEC_CANDIDATES))


def gpu_count() -> int:
    """Log the GPU, or why there is none, and return the count. Call it first, so the device shows in the job log."""
    import torch

    if torch.cuda.is_available():
        logger.info("GPU available: %s", torch.cuda.get_device_name(0))
        return torch.cuda.device_count()
    logger.warning("No GPU available: training will run on CPU")
    try:
        ctypes.CDLL("libcuda.so.1")
        libcuda = "loads"
    except OSError as exc:
        libcuda = str(exc)
    logger.warning(
        "GPU diagnostics: torch CUDA %s, /dev/nvidia* %s, /usr/local/nvidia %s, LD_LIBRARY_PATH %s, libcuda.so.1 %s",
        torch.version.cuda,
        sorted(glob.glob("/dev/nvidia*")),
        sorted(str(p) for p in Path("/usr/local/nvidia").glob("*/*"))[:20],
        os.environ.get("LD_LIBRARY_PATH"),
        libcuda,
    )
    return 0
