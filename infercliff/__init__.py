"""InferCliff: Reproducible, arXiv-calibrated LLM inference roofline, KV-cache & spec-decode cliff benchmarker."""

from .presets import GPUS, MODELS, SPEC_PROFILES
from .engine import (
    compute_roofline,
    find_spec_decode_cliff,
    simulate_trace,
    generate_synthetic_trace,
    export_frontier_dataset,
)

__version__ = "0.2.0"
__all__ = [
    "GPUS",
    "MODELS",
    "SPEC_PROFILES",
    "compute_roofline",
    "find_spec_decode_cliff",
    "simulate_trace",
    "generate_synthetic_trace",
    "export_frontier_dataset",
]
