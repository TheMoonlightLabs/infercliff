"""Hardware, model, and arXiv-calibrated speculative decoding presets for InferCliff."""

from typing import Dict, Any

DTYPE_BYTES: Dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
    "nvfp4": 0.5,
}

GPUS: Dict[str, Dict[str, Any]] = {
    "h100-sxm": {
        "name": "NVIDIA H100 SXM 80GB",
        "vram_gb": 80.0,
        "mem_bw_gb_s": 3350.0,
        "tflops_bf16": 989.0,
        "tflops_fp8": 1979.0,
        "tflops_nvfp4": 1979.0,  # emulated via fp8 tensor cores
        "tile_alignment": 16,
    },
    "b200-sxm": {
        "name": "NVIDIA B200 SXM 192GB (Blackwell NVFP4)",
        "vram_gb": 192.0,
        "mem_bw_gb_s": 8000.0,
        "tflops_bf16": 2250.0,
        "tflops_fp8": 4500.0,
        "tflops_nvfp4": 9000.0,  # native NVFP4 tensor cores
        "tile_alignment": 32,
    },
    "a100-sxm": {
        "name": "NVIDIA A100 SXM 80GB",
        "vram_gb": 80.0,
        "mem_bw_gb_s": 2039.0,
        "tflops_bf16": 312.0,
        "tflops_fp8": 312.0,
        "tflops_nvfp4": 312.0,
        "tile_alignment": 16,
    },
    "l40s-48gb": {
        "name": "NVIDIA L40S 48GB",
        "vram_gb": 48.0,
        "mem_bw_gb_s": 864.0,
        "tflops_bf16": 362.0,
        "tflops_fp8": 733.0,
        "tflops_nvfp4": 733.0,
        "tile_alignment": 16,
    },
    "ascend-950dt": {
        "name": "Ascend 950DT (PlateauTree arXiv:2612.40521)",
        "vram_gb": 128.0,
        "mem_bw_gb_s": 3200.0,
        "tflops_bf16": 1000.0,
        "tflops_fp8": 2000.0,
        "tflops_nvfp4": 2000.0,
        "tile_alignment": 16,
    },
}

MODELS: Dict[str, Dict[str, Any]] = {
    "llama-3.1-70b": {
        "name": "Llama-3.1-70B-Instruct",
        "arch": "gqa",
        "total_params_b": 70.6,
        "active_params_b": 70.6,
        "num_layers": 80,
        "num_kv_heads": 8,
        "head_dim": 128,
        "default_weight_dtype": "fp8",
        "default_kv_dtype": "fp8",
        "source": "Meta Llama 3.1",
    },
    "qwen4-35b-a3b-hybrid": {
        "name": "Qwen4-35B-A3B (Hybrid QSA/Gated-DeltaNet NVFP4)",
        "arch": "hybrid_gdn",
        "total_params_b": 35.0,
        "active_params_b": 3.0,
        "num_layers": 40,
        "attn_layer_fraction": 0.25,  # 75% Gated DeltaNet recurrent state, 25% QSA KV
        "num_kv_heads": 4,
        "head_dim": 128,
        "gdn_state_mb_per_seq": 18.0,  # fixed recurrent state per active sequence
        "default_weight_dtype": "nvfp4",
        "default_kv_dtype": "fp8",
        "source": "r/LocalLLaMA (583 upvotes) & PlateauTree arXiv:2612.40521",
    },
    "deepseek-v3-671b": {
        "name": "DeepSeek-V3-671B (MLA MoE)",
        "arch": "mla",
        "total_params_b": 671.0,
        "active_params_b": 37.0,
        "num_layers": 61,
        "mla_kv_lora_rank": 512,
        "mla_qk_rope_head_dim": 64,
        "default_weight_dtype": "fp8",
        "default_kv_dtype": "fp8",
        "source": "DeepSeek-V3 MLA",
    },
    "kimi-k3-moe": {
        "name": "Kimi-K3 Frontier MoE (TorchSpec arXiv:2612.40677)",
        "arch": "mla",
        "total_params_b": 512.0,
        "active_params_b": 32.0,
        "num_layers": 64,
        "mla_kv_lora_rank": 512,
        "mla_qk_rope_head_dim": 64,
        "default_weight_dtype": "fp8",
        "default_kv_dtype": "fp8",
        "source": "TorchSpec arXiv:2612.40677",
    },
    "ouro-1.4b-looped": {
        "name": "Ouro-1.4B Looped Transformer (arXiv:2612.41143)",
        "arch": "looped_kv",
        "total_params_b": 1.4,
        "active_params_b": 1.4,
        "num_layers": 24,
        "loop_passes": 4,
        "num_kv_heads": 4,
        "head_dim": 128,
        "default_weight_dtype": "bf16",
        "default_kv_dtype": "bf16",
        "source": "Looped-KV arXiv:2612.41143",
    },
}

SPEC_PROFILES: Dict[str, Dict[str, Any]] = {
    "eagle-3": {
        "name": "EAGLE-3 Draft Head",
        "draft_k": 5,
        "acceptance_rate": 0.78,
        "draft_overhead_ratio": 0.14,
        "verify_compute_factor": 1.0,
        "source": "EAGLE-3 / TorchSpec arXiv:2612.40677",
    },
    "dflash2": {
        "name": "DFlash2 (TorchSpec Kimi-K3 Calibration)",
        "draft_k": 6,
        "acceptance_rate": 0.80,
        "draft_overhead_ratio": 0.13,
        "verify_compute_factor": 0.95,
        "source": "TorchSpec arXiv:2612.40677 (2.1x @ c=1 -> 1.16x @ c=32)",
    },
    "plateautree": {
        "name": "PlateauTree Comb Draft-Tree (TREE_MODE=auto)",
        "draft_k": 8,
        "acceptance_rate": 0.72,
        "draft_overhead_ratio": 0.15,
        "verify_compute_factor": 0.90,
        "source": "PlateauTree arXiv:2612.40521 (+15.7% over linear spec)",
    },
}
