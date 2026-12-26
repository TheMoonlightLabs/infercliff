"""InferCliff: Reproducible, arXiv-calibrated LLM inference roofline, KV-cache & spec-decode cliff benchmarker."""

from .model import (
    HardwareSpec,
    ModelSpec,
    RooflineResult,
    SpecDecodeResult,
    compute_roofline as compute_roofline_v1,
    compute_spec_decode_cliff,
)
from .presets import GPUS, MODELS, SPEC_PROFILES
from .engine import (
    compute_roofline,
    find_spec_decode_cliff,
    simulate_trace,
    generate_synthetic_trace,
    export_frontier_dataset,
)

__version__ = "0.2.1"
__all__ = [
    "HardwareSpec",
    "ModelSpec",
    "RooflineResult",
    "SpecDecodeResult",
    "compute_roofline_v1",
    "compute_spec_decode_cliff",
    "GPUS",
    "MODELS",
    "SPEC_PROFILES",
    "compute_roofline",
    "find_spec_decode_cliff",
    "simulate_trace",
    "generate_synthetic_trace",
    "export_frontier_dataset",
]

