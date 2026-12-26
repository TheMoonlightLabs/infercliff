"""CLI entrypoint for InferCliff (`python3 -m infercliff.cli ...`)."""

import argparse
import json
import sys
from pathlib import Path

from .engine import (
    compute_roofline,
    export_frontier_dataset,
    find_spec_decode_cliff,
    generate_synthetic_trace,
    simulate_trace,
)
from .presets import GPUS, MODELS, SPEC_PROFILES


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="infercliff", description="Reproducible LLM inference roofline & spec-decode cliff benchmarker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("presets", help="List available GPU, model, and spec-decode presets")

    p_roof = sub.add_parser("roofline", help="Compute KV-cache VRAM and decode roofline")
    p_roof.add_argument("--model", default="qwen4-35b-a3b-hybrid")
    p_roof.add_argument("--gpu", default="b200-sxm")
    p_roof.add_argument("--concurrency", type=int, default=16)
    p_roof.add_argument("--prompt-len", type=int, default=4096)
    p_roof.add_argument("--output-len", type=int, default=512)
    p_roof.add_argument("--tp", type=int, default=1)
    p_roof.add_argument("--prefix-hit", type=float, default=0.0)

    p_cliff = sub.add_parser("cliff", help="Find speculative decoding concurrency cliff")
    p_cliff.add_argument("--model", default="llama-3.1-70b")
    p_cliff.add_argument("--gpu", default="h100-sxm")
    p_cliff.add_argument("--spec", default="dflash2")
    p_cliff.add_argument("--tp", type=int, default=1)

    p_trace = sub.add_parser("trace", help="Run trace-driven workload simulation")
    p_trace.add_argument("--model", default="qwen4-35b-a3b-hybrid")
    p_trace.add_argument("--gpu", default="b200-sxm")
    p_trace.add_argument("--spec", default="dflash2")
    p_trace.add_argument("--requests", type=int, default=40)
    p_trace.add_argument("--trace-file", type=str, default=None)

    p_exp = sub.add_parser("export-dataset", help="Export full reproducible frontier benchmark dataset JSON")
    p_exp.add_argument("--out", type=str, default=None)

    args = parser.parse_args(argv)

    if args.cmd == "presets":
        out = {"gpus": list(GPUS.keys()), "models": list(MODELS.keys()), "spec_profiles": list(SPEC_PROFILES.keys())}
    elif args.cmd == "roofline":
        out = compute_roofline(
            model=args.model,
            gpu=args.gpu,
            concurrency=args.concurrency,
            prompt_len=args.prompt_len,
            output_len=args.output_len,
            tp_size=args.tp,
            prefix_hit_ratio=args.prefix_hit,
        )
    elif args.cmd == "cliff":
        out = find_spec_decode_cliff(model=args.model, gpu=args.gpu, spec_profile=args.spec, tp_size=args.tp)
    elif args.cmd == "trace":
        if args.trace_file:
            trace = [json.loads(line) for line in Path(args.trace_file).read_text().splitlines() if line.strip()]
        else:
            trace = generate_synthetic_trace(num_requests=args.requests)
        out = simulate_trace(trace, model=args.model, gpu=args.gpu, spec_profile=args.spec)
    elif args.cmd == "export-dataset":
        out = export_frontier_dataset()
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, indent=2))
            print(json.dumps({"ok": True, "written": args.out, "benchmarks": len(out["benchmarks"])}))
            return 0
    else:
        return 1

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
