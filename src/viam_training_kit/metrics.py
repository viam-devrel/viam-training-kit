"""model_metrics.json: the training curves Viam charts on the model's page."""

from __future__ import annotations

import json
import math
from pathlib import Path

METRICS_FILE = "model_metrics.json"  # Viam reads it from the model output directory


def number(v) -> int | float | None:
    """A Python number for ints, floats and numpy/torch scalars; None for anything else, including bool."""
    if hasattr(v, "item"):
        try:
            v = v.item()
        except (ValueError, RuntimeError):  # non-scalar array or tensor
            return None
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def model_metrics(rows: list[dict], keys: tuple[str, ...]) -> dict[str, list[float]]:
    """One list per key, in row order. Viam drops values that aren't lists, and its JSON parse fails on NaN."""
    out: dict[str, list[float]] = {}
    for row in rows:
        for key in keys:
            v = number(row.get(key))
            if v is not None and math.isfinite(v):
                out.setdefault(key, []).append(float(v))
    return out


def write_model_metrics(output_dir: Path, rows: list[dict], keys: tuple[str, ...]) -> Path:
    path = Path(output_dir) / METRICS_FILE
    path.write_text(json.dumps(model_metrics(rows, keys)))
    return path
