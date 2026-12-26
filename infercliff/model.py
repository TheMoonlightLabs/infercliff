"""Core analytical roofline, KV-cache VRAM, and spec-decode cliff models."""

from dataclasses import dataclass, asdict
from typing import Dict, Any, List


KV_BYTES_PER_ELEM = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "nvfp4": 0.5,
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype: str = "fp8"
    weight_bytes_per_param: float = 0.5  # default INT4/NVFP4
    vision_tokens_per_req: int = 0

    def validate(self) -> None:
        if self.params_b <= 0 or self.num_layers <= 0 or self.num_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("Model dimensions (params_b, num_layers, num_kv_heads, head_dim) must be > 0")
        if self.kv_dtype not in KV_BYTES_PER_ELEM:
            raise ValueError(f"Unsupported kv_dtype '{self.kv_dtype}'. Choose from {list(KV_BYTES_PER_ELEM)}")
        if self.weight_bytes_per_param <= 0:
            raise ValueError("weight_bytes_per_param must be > 0")
        if self.vision_tokens_per_req < 0:
            raise ValueError("vision_tokens_per_req must be >= 0")


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    vram_gb: float
    mem_bw_gbps: float
    tflops_fp16: float

    def validate(self) -> None:
        if self.vram_gb <= 0 or self.mem_bw_gbps <= 0 or self.tflops_fp16 <= 0:
            raise ValueError("Hardware specs (vram_gb, mem_bw_gbps, tflops_fp16) must be > 0")


@dataclass(frozen=True)
class RooflineResult:
    weights_gb: float
    kv_per_token_kb: float
    kv_total_gb: float
    total_vram_gb: float
    fits_in_vram: bool
    max_concurrency: int
    ridge_point_flops_per_byte: float
    arithmetic_intensity: float
    bottleneck: str
    estimated_tok_s: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpecDecodePoint:
    concurrency: int
    baseline_tok_s: float
    spec_tok_s: float
    speedup: float
    is_cliff: bool


@dataclass(frozen=True)
class SpecDecodeResult:
    mean_accepted_tokens: float
    cliff_concurrency: int | None
    points: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_roofline(
    model: ModelSpec,
    hw: HardwareSpec,
    seq_len: int = 4096,
    concurrency: int = 1,
) -> RooflineResult:
    model.validate()
    hw.validate()
    if seq_len <= 0 or concurrency <= 0:
        raise ValueError("seq_len and concurrency must be > 0")

    weights_bytes = model.params_b * 1e9 * model.weight_bytes_per_param
    weights_gb = weights_bytes / (1024.0 ** 3)
    kv_bytes = KV_BYTES_PER_ELEM[model.kv_dtype]
    # 2 tensors (K and V) * layers * kv_heads * head_dim * bytes
    kv_per_token_bytes = 2.0 * model.num_layers * model.num_kv_heads * model.head_dim * kv_bytes
    kv_per_token_kb = kv_per_token_bytes / 1024.0

    effective_tokens = seq_len + model.vision_tokens_per_req
    kv_total_gb = (kv_per_token_bytes * effective_tokens * concurrency) / (1024.0 ** 3)
    total_vram_gb = weights_gb + kv_total_gb
    fits_in_vram = total_vram_gb <= hw.vram_gb

    available_kv_gb = max(0.0, hw.vram_gb - weights_gb)
    kv_per_req_gb = (kv_per_token_bytes * effective_tokens) / (1024.0 ** 3)
    max_concurrency = int(available_kv_gb // kv_per_req_gb) if kv_per_req_gb > 0 else 0

    # Decode roofline: 2 * params_b * concurrency FLOPs per step; bytes = weights + kv_read
    ridge_point = (hw.tflops_fp16 * 1e12) / (hw.mem_bw_gbps * 1e9)
    flops_per_step = 2.0 * (model.params_b * 1e9) * concurrency
    bytes_per_step = weights_bytes + (kv_per_token_bytes * effective_tokens * concurrency)
    arithmetic_intensity = flops_per_step / bytes_per_step

    if arithmetic_intensity < ridge_point:
        bottleneck = "memory_bandwidth"
        step_time_s = bytes_per_step / (hw.mem_bw_gbps * 1e9)
    else:
        bottleneck = "compute"
        step_time_s = flops_per_step / (hw.tflops_fp16 * 1e12)

    estimated_tok_s = concurrency / step_time_s if step_time_s > 0 else 0.0

    return RooflineResult(
        weights_gb=round(weights_gb, 3),
        kv_per_token_kb=round(kv_per_token_kb, 3),
        kv_total_gb=round(kv_total_gb, 3),
        total_vram_gb=round(total_vram_gb, 3),
        fits_in_vram=fits_in_vram,
        max_concurrency=max_concurrency,
        ridge_point_flops_per_byte=round(ridge_point, 2),
        arithmetic_intensity=round(arithmetic_intensity, 2),
        bottleneck=bottleneck,
        estimated_tok_s=round(estimated_tok_s, 2),
    )


def compute_spec_decode_cliff(
    model: ModelSpec,
    hw: HardwareSpec,
    seq_len: int = 4096,
    alpha: float = 0.75,
    draft_k: int = 4,
    draft_overhead_ratio: float = 0.12,
    concurrencies: List[int] | None = None,
) -> SpecDecodeResult:
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if draft_k <= 0:
        raise ValueError("draft_k must be > 0")
    if draft_overhead_ratio < 0:
        raise ValueError("draft_overhead_ratio must be >= 0")

    if concurrencies is None:
        concurrencies = [1, 2, 4, 8, 16, 32, 64]

    # Expected accepted tokens per verification step: (1 - alpha^(k+1)) / (1 - alpha)
    if alpha == 1.0:
        mean_accepted = float(draft_k + 1)
    else:
        mean_accepted = (1.0 - (alpha ** (draft_k + 1))) / (1.0 - alpha)

    points: List[Dict[str, Any]] = []
    cliff_concurrency: int | None = None

    for c in concurrencies:
        base = compute_roofline(model, hw, seq_len=seq_len, concurrency=c)
        # At higher concurrency, verification of (k+1) tokens shifts toward compute-bound
        verify_cost = 1.0 + (draft_k * 0.08 * min(c, 32) / 4.0)
        draft_cost = draft_k * draft_overhead_ratio
        effective_step_multiplier = verify_cost + draft_cost
        spec_tok_s = (base.estimated_tok_s * mean_accepted) / effective_step_multiplier
        speedup = spec_tok_s / base.estimated_tok_s if base.estimated_tok_s > 0 else 0.0
        is_cliff = speedup < 1.0
        if is_cliff and cliff_concurrency is None:
            cliff_concurrency = c
        points.append(
            asdict(
                SpecDecodePoint(
                    concurrency=c,
                    baseline_tok_s=round(base.estimated_tok_s, 2),
                    spec_tok_s=round(spec_tok_s, 2),
                    speedup=round(speedup, 3),
                    is_cliff=is_cliff,
                )
            )
        )

    return SpecDecodeResult(
        mean_accepted_tokens=round(mean_accepted, 3),
        cliff_concurrency=cliff_concurrency,
        points=points,
    )
