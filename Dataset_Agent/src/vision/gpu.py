"""One process-wide lock so the agent's vision models never run on the GPU at the same time."""
from __future__ import annotations

import os
import threading
from pathlib import Path

GPU_LOCK = threading.Lock()
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() and os.getenv("CV_AGENT_DEVICE", "") != "cpu" else "cpu"


def model_cache(data_dir: Path | str | None = None) -> str:
    """Shared cache with the Lab, so GDINO/OWLv2 weights are downloaded only once."""
    configured = os.getenv("CV_AGENT_MODEL_CACHE")
    if configured:
        return configured
    return str(Path(data_dir or DATA_DIR) / "lab" / "model-cache")
