"""CLI for InferCliff."""

import argparse
import json
import sys

from .model import HardwareSpec, ModelSpec, compute_roofline, compute_spec_decode_cliff


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="infercliff", description="Zero-GPU LLM Inference Roofline & Spec-Decode Cliff Benchmarker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("roofline", "cliff"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="llama3-70b-fp8")
        p.add_argument("--params-b", type=float, default=70.0)
        p.add_argument("--layers", type=int, default=80)
        p.add_argument("--kv-heads", type=int, default=8)
        p.add_argument("--head-dim", type=int, default=128)
        p.add_argument("--kv-dtype", default="fp8", choices=["fp16", "bf16", "fp8", "nvfp4"])
        p.add_argument("--weight-bytes", type=float, default=1.0)
        p.add_argument("--vision-tokens", type=int, default=0)
        p.add_argument("--hw", default="H100-80GB")
        p.add_argument("--vram-gb", type=float, default=80.0)
        p.add_argument("--mem-bw-gbps", type=float, default=3350.0)
        p.add_argument("--tflops", type=float, default=989.0)
        p.add_argument("--seq-len", type=int, default=4096)
        if name == "roofline":
            p.add_argument("--concurrency", type=int, default=1)
        else:
            p.add_argument("--alpha", type=float, default=0.75)
            p.add_argument("--draft-k", type=int, default=4)
            p.add_argument("--draft-overhead", type=float, default=0.12)

    args = parser.parse_args(argv)
    model = ModelSpec(
        name=args.model,
        params_b=args.params_b,
        num_layers=args.layers,
        num_kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        kv_dtype=args.kv_dtype,
        weight_bytes_per_param=args.weight_bytes,
        vision_tokens_per_req=args.vision_tokens,
    )
    hw = HardwareSpec(
        name=args.hw,
        vram_gb=args.vram_gb,
        mem_bw_gbps=args.mem_bw_gbps,
        tflops_fp16=args.tflops,
    )

    if args.cmd == "roofline":
        res = compute_roofline(model, hw, seq_len=args.seq_len, concurrency=args.concurrency)
    else:
        res = compute_spec_decode_cliff(
            model,
            hw,
            seq_len=args.seq_len,
            alpha=args.alpha,
            draft_k=args.draft_k,
            draft_overhead_ratio=args.draft_overhead,
        )

    print(json.dumps(res.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
