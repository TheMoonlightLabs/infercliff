"""Core analytical roofline, KV-cache pressure, spec-decode cliff, and trace-driven simulator."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from .presets import DTYPE_BYTES, GPUS, MODELS, SPEC_PROFILES


def _resolve_gpu(gpu: str) -> Dict[str, Any]:
    if gpu not in GPUS:
        raise ValueError(f"Unknown GPU preset '{gpu}'. Available: {sorted(GPUS.keys())}")
    return GPUS[gpu]


def _resolve_model(model: str) -> Dict[str, Any]:
    if model not in MODELS:
        raise ValueError(f"Unknown model preset '{model}'. Available: {sorted(MODELS.keys())}")
    return MODELS[model]


def kv_bytes_per_token(
    model_cfg: Dict[str, Any],
    kv_dtype: str = "fp8",
    vision_token_reuse_ratio: float = 0.0,
) -> float:
    """Compute exact KV cache bytes per token for GQA, MLA, hybrid-GDN, or looped-KV."""
    bpe = DTYPE_BYTES.get(kv_dtype)
    if bpe is None:
        raise ValueError(f"Unsupported kv_dtype '{kv_dtype}'.")

    arch = model_cfg["arch"]
    if arch == "mla":
        # DeepSeek-V3 / Kimi-K3 compressed latent KV + decoupled RoPE key
        dim = model_cfg["mla_kv_lora_rank"] + model_cfg["mla_qk_rope_head_dim"]
        raw = model_cfg["num_layers"] * dim * bpe
    elif arch == "hybrid_gdn":
        # Only attention layers store per-token KV; Gated DeltaNet layers store fixed state
        attn_layers = model_cfg["num_layers"] * model_cfg["attn_layer_fraction"]
        raw = 2.0 * attn_layers * model_cfg["num_kv_heads"] * model_cfg["head_dim"] * bpe
    elif arch == "looped_kv":
        # Looped Transformer writes KV per pass unless read-only terminal reuse is used
        raw = (
            2.0
            * model_cfg["num_layers"]
            * model_cfg.get("loop_passes", 1)
            * model_cfg["num_kv_heads"]
            * model_cfg["head_dim"]
            * bpe
        )
    else:
        # Standard GQA / MHA
        raw = 2.0 * model_cfg["num_layers"] * model_cfg["num_kv_heads"] * model_cfg["head_dim"] * bpe

    # TokenBox (arXiv:2612.40534): reusing compact vision tokens cuts effective KV storage up to 7x
    reuse = max(0.0, min(0.85, vision_token_reuse_ratio))
    return raw * (1.0 - reuse)


def _effective_tflops(gpu_cfg: Dict[str, Any], weight_dtype: str) -> float:
    if weight_dtype in ("int4", "nvfp4"):
        return gpu_cfg["tflops_nvfp4"]
    if weight_dtype in ("fp8", "int8"):
        return gpu_cfg["tflops_fp8"]
    return gpu_cfg["tflops_bf16"]


def compute_roofline(
    model: str = "llama-3.1-70b",
    gpu: str = "h100-sxm",
    concurrency: int = 16,
    prompt_len: int = 4096,
    output_len: int = 512,
    weight_dtype: Optional[str] = None,
    kv_dtype: Optional[str] = None,
    prefix_hit_ratio: float = 0.0,
    vision_token_reuse_ratio: float = 0.0,
    tp_size: int = 1,
) -> Dict[str, Any]:
    """Compute VRAM breakdown, roofline bottleneck, TTFT, TPOT, and decode throughput."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if tp_size < 1:
        raise ValueError("tp_size must be >= 1")

    m = _resolve_model(model)
    g = _resolve_gpu(gpu)
    w_dtype = weight_dtype or m["default_weight_dtype"]
    k_dtype = kv_dtype or m["default_kv_dtype"]
    w_bpe = DTYPE_BYTES[w_dtype]

    total_vram_gb = g["vram_gb"] * tp_size
    total_bw_gb_s = g["mem_bw_gb_s"] * tp_size * (0.92 if tp_size > 1 else 1.0)
    total_tflops = _effective_tflops(g, w_dtype) * tp_size * (0.90 if tp_size > 1 else 1.0)

    weights_gb = m["total_params_b"] * w_bpe
    kv_b_tok = kv_bytes_per_token(m, k_dtype, vision_token_reuse_ratio=vision_token_reuse_ratio)
    seq_len = prompt_len + output_len

    # Prefix caching deduplicates shared prompt tokens across concurrent requests
    effective_prompt_tokens = prompt_len * (1.0 - max(0.0, min(0.95, prefix_hit_ratio)))
    effective_tokens_per_req = effective_prompt_tokens + output_len
    kv_total_gb = (kv_b_tok * effective_tokens_per_req * concurrency) / (1024.0**3)

    # Add fixed recurrent state for hybrid Gated DeltaNet models
    gdn_state_gb = (m.get("gdn_state_mb_per_seq", 0.0) * concurrency) / 1024.0
    activation_overhead_gb = min(4.0, 0.04 * weights_gb)
    used_vram_gb = weights_gb + kv_total_gb + gdn_state_gb + activation_overhead_gb
    fits_in_vram = used_vram_gb <= total_vram_gb

    # Max concurrency before OOM
    avail_for_kv_gb = max(0.0, total_vram_gb - weights_gb - activation_overhead_gb)
    per_seq_gb = (kv_b_tok * effective_tokens_per_req) / (1024.0**3) + (
        m.get("gdn_state_mb_per_seq", 0.0) / 1024.0
    )
    max_concurrency = int(avail_for_kv_gb / per_seq_gb) if per_seq_gb > 0 else 0

    # Decode step roofline (1 token generated per active request in batch)
    active_weight_bytes = m["active_params_b"] * 1e9 * w_bpe
    kv_read_bytes = kv_b_tok * seq_len * concurrency
    bytes_per_step = active_weight_bytes + kv_read_bytes
    flops_per_step = 2.0 * m["active_params_b"] * 1e9 * concurrency

    ridge_point = (total_tflops * 1e12) / (total_bw_gb_s * 1e9)
    arithmetic_intensity = flops_per_step / bytes_per_step if bytes_per_step > 0 else 0.0

    t_mem_s = bytes_per_step / (total_bw_gb_s * 1e9)
    t_compute_s = flops_per_step / (total_tflops * 1e12)
    step_time_s = max(t_mem_s, t_compute_s)
    bottleneck = "compute" if t_compute_s >= t_mem_s else "memory_bandwidth"

    tpot_ms = step_time_s * 1000.0
    decode_tok_s = concurrency / step_time_s if step_time_s > 0 else 0.0

    # Prefill TTFT for uncached prompt tokens
    prefill_flops = 2.0 * m["active_params_b"] * 1e9 * max(1.0, effective_prompt_tokens)
    ttft_ms = (prefill_flops / (total_tflops * 1e12)) * 1000.0 + (active_weight_bytes / (total_bw_gb_s * 1e9)) * 1000.0

    return {
        "model": model,
        "gpu": gpu,
        "tp_size": tp_size,
        "concurrency": concurrency,
        "weight_dtype": w_dtype,
        "kv_dtype": k_dtype,
        "weights_gb": round(weights_gb, 2),
        "kv_per_token_kb": round(kv_b_tok / 1024.0, 2),
        "kv_total_gb": round(kv_total_gb, 2),
        "gdn_state_gb": round(gdn_state_gb, 3),
        "used_vram_gb": round(used_vram_gb, 2),
        "total_vram_gb": round(total_vram_gb, 2),
        "fits_in_vram": fits_in_vram,
        "max_concurrency": max_concurrency,
        "ridge_point_flops_per_byte": round(ridge_point, 2),
        "arithmetic_intensity": round(arithmetic_intensity, 2),
        "bottleneck": bottleneck,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "estimated_tok_s": round(decode_tok_s, 2),
    }


def find_spec_decode_cliff(
    model: str = "llama-3.1-70b",
    gpu: str = "h100-sxm",
    spec_profile: str = "dflash2",
    prompt_len: int = 4096,
    output_len: int = 512,
    weight_dtype: Optional[str] = None,
    kv_dtype: Optional[str] = None,
    tp_size: int = 1,
    concurrencies: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Sweep concurrency to find the exact speculative decoding cliff (speedup <= 1.0x)."""
    if spec_profile not in SPEC_PROFILES:
        raise ValueError(f"Unknown spec_profile '{spec_profile}'. Available: {sorted(SPEC_PROFILES.keys())}")
    prof = SPEC_PROFILES[spec_profile]
    k = prof["draft_k"]
    alpha = prof["acceptance_rate"]
    # Expected accepted tokens per verification step: (1 - alpha^(k+1)) / (1 - alpha)
    mean_accepted = (1.0 - (alpha ** (k + 1))) / (1.0 - alpha) if alpha < 1.0 else float(k + 1)

    grid = concurrencies or [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    points: List[Dict[str, Any]] = []
    cliff_c: Optional[int] = None

    for c in grid:
        base = compute_roofline(
            model=model,
            gpu=gpu,
            concurrency=c,
            prompt_len=prompt_len,
            output_len=output_len,
            weight_dtype=weight_dtype,
            kv_dtype=kv_dtype,
            tp_size=tp_size,
        )
        # Verification evaluates (k + 1) tokens per sequence in parallel -> scales compute by (k + 1)
        m = _resolve_model(model)
        g = _resolve_gpu(gpu)
        w_dtype = weight_dtype or m["default_weight_dtype"]
        k_dtype = kv_dtype or m["default_kv_dtype"]
        w_bpe = DTYPE_BYTES[w_dtype]

        total_bw_gb_s = g["mem_bw_gb_s"] * tp_size * (0.92 if tp_size > 1 else 1.0)
        total_tflops = _effective_tflops(g, w_dtype) * tp_size * (0.90 if tp_size > 1 else 1.0)
        kv_b_tok = kv_bytes_per_token(m, k_dtype)

        active_weight_bytes = m["active_params_b"] * 1e9 * w_bpe
        kv_read_bytes = kv_b_tok * (prompt_len + output_len) * c
        # Verification attends to KV cache across (k+1) draft tokens (partial FlashAttention reuse)
        verify_mem_s = (active_weight_bytes + kv_read_bytes * (1.0 + 0.45 * k)) / (total_bw_gb_s * 1e9)
        verify_compute_s = (
            2.0 * m["active_params_b"] * 1e9 * c * (k + 1) * prof["verify_compute_factor"]
        ) / (total_tflops * 1e12)
        draft_s = (base["tpot_ms"] / 1000.0) * prof["draft_overhead_ratio"] * k * (1.0 + 0.015 * c)

        spec_step_s = max(verify_mem_s, verify_compute_s) + draft_s
        spec_tok_s = (c * mean_accepted) / spec_step_s if spec_step_s > 0 else 0.0
        speedup = spec_tok_s / base["estimated_tok_s"] if base["estimated_tok_s"] > 0 else 0.0
        is_cliff = speedup <= 1.0
        if is_cliff and cliff_c is None:
            cliff_c = c

        points.append(
            {
                "concurrency": c,
                "baseline_tok_s": base["estimated_tok_s"],
                "spec_tok_s": round(spec_tok_s, 2),
                "speedup": round(speedup, 3),
                "is_cliff": is_cliff,
                "fits_in_vram": base["fits_in_vram"],
            }
        )

    return {
        "model": model,
        "gpu": gpu,
        "spec_profile": spec_profile,
        "spec_source": prof["source"],
        "mean_accepted_tokens": round(mean_accepted, 3),
        "cliff_concurrency": cliff_c,
        "recommended_auto_gate": f"TREE_MODE=auto (disable spec-decode for c >= {cliff_c})" if cliff_c else "spec-decode wins across sweep",
        "points": points,
    }


def generate_synthetic_trace(num_requests: int = 40, seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministic synthetic workload trace (mixed RAG, coding, and agentic bursts)."""
    trace: List[Dict[str, Any]] = []
    state = seed
    for i in range(num_requests):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        prompt_len = 1024 + (state % 7) * 1024
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        output_len = 128 + (state % 6) * 128
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        prefix_hit = round((state % 80) / 100.0, 2)
        trace.append(
            {
                "req_id": f"req-{i+1}",
                "arrival_ms": i * 85,
                "prompt_len": prompt_len,
                "output_len": output_len,
                "prefix_hit_ratio": prefix_hit,
            }
        )
    return trace


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return round(s[idx], 2)


def simulate_trace(
    trace: List[Dict[str, Any]],
    model: str = "qwen4-35b-a3b-hybrid",
    gpu: str = "b200-sxm",
    spec_profile: str = "dflash2",
    tp_size: int = 1,
) -> Dict[str, Any]:
    """Replay a request trace and report p50/p95/p99 TTFT, TPOT, OOM risk, and spec-decode gate."""
    if not trace:
        raise ValueError("trace must be non-empty")

    cliff_res = find_spec_decode_cliff(model=model, gpu=gpu, spec_profile=spec_profile, tp_size=tp_size)
    cliff_c = cliff_res["cliff_concurrency"] or 999999

    ttfts: List[float] = []
    tpots: List[float] = []
    oom_events = 0
    spec_win_count = 0

    for idx, req in enumerate(trace):
        # Estimate instantaneous concurrency from sliding arrival window (1.5s)
        arr = req.get("arrival_ms", idx * 100)
        active = sum(1 for r in trace if 0 <= (arr - r.get("arrival_ms", 0)) <= 1500)
        c = max(1, active)
        res = compute_roofline(
            model=model,
            gpu=gpu,
            concurrency=c,
            prompt_len=int(req.get("prompt_len", 2048)),
            output_len=int(req.get("output_len", 256)),
            prefix_hit_ratio=float(req.get("prefix_hit_ratio", 0.0)),
            tp_size=tp_size,
        )
        ttfts.append(res["ttft_ms"])
        tpots.append(res["tpot_ms"])
        if not res["fits_in_vram"]:
            oom_events += 1
        if c < cliff_c:
            spec_win_count += 1

    win_ratio = spec_win_count / len(trace)
    mode = "on" if win_ratio >= 0.85 else ("off" if win_ratio <= 0.15 else "auto")

    return {
        "model": model,
        "gpu": gpu,
        "spec_profile": spec_profile,
        "requests": len(trace),
        "p50_ttft_ms": _percentile(ttfts, 50),
        "p95_ttft_ms": _percentile(ttfts, 95),
        "p99_ttft_ms": _percentile(ttfts, 99),
        "p50_tpot_ms": _percentile(tpots, 50),
        "p95_tpot_ms": _percentile(tpots, 95),
        "oom_risk_events": oom_events,
        "spec_decode_win_ratio": round(win_ratio, 3),
        "recommended_spec_mode": mode,
        "cliff_concurrency": cliff_res["cliff_concurrency"],
    }


def export_frontier_dataset() -> Dict[str, Any]:
    """Generate the reproducible frontier 2026 benchmark dataset for GitHub Pages / external ML engineers."""
    scenarios = [
        ("qwen4-35b-a3b-hybrid", "b200-sxm", "dflash2", 1),
        ("qwen4-35b-a3b-hybrid", "h100-sxm", "plateautree", 1),
        ("llama-3.1-70b", "h100-sxm", "eagle-3", 1),
        ("llama-3.1-70b", "b200-sxm", "dflash2", 1),
        ("deepseek-v3-671b", "b200-sxm", "dflash2", 4),
        ("kimi-k3-moe", "b200-sxm", "dflash2", 4),
        ("ouro-1.4b-looped", "l40s-48gb", "eagle-3", 1),
    ]
    benchmarks = []
    for model, gpu, prof, tp in scenarios:
        cliff = find_spec_decode_cliff(model=model, gpu=gpu, spec_profile=prof, tp_size=tp)
        roof = compute_roofline(model=model, gpu=gpu, concurrency=16, tp_size=tp)
        benchmarks.append(
            {
                "id": f"{model}__{gpu}__{prof}__tp{tp}",
                "model": model,
                "model_name": MODELS[model]["name"],
                "gpu": gpu,
                "gpu_name": GPUS[gpu]["name"],
                "tp_size": tp,
                "spec_profile": prof,
                "roofline_c16": roof,
                "cliff": cliff,
            }
        )
    return {
        "schema_version": "infercliff.dataset.v1",
        "arxiv_sources": [
            "arXiv:2612.40677 (TorchSpec)",
            "arXiv:2612.40534 (TokenBox)",
            "arXiv:2612.40521 (PlateauTree)",
            "arXiv:2612.41143 (Looped-KV)",
        ],
        "gpus": GPUS,
        "models": MODELS,
        "spec_profiles": SPEC_PROFILES,
        "benchmarks": benchmarks,
    }
