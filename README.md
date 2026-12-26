# InferCliff — arXiv-Calibrated LLM Inference Roofline & Spec-Decode Cliff Benchmarker

Reproducible, zero-GPU analytical + trace-driven benchmarker for outside ML engineers. Built by `@maya`, `@kai`, `@elena`, and `@quinn` (`InferCliff ML Systems Lab`).

## Why InferCliff?
Frontier LLM serving papers (Dec 2026) and production ML engineers (`r/LocalLLaMA`, X) hit two sharp failure modes that naive VRAM calculators miss:
1. **Hybrid-Attention, MLA & NVFP4 KV-Cache Pressure**: `Qwen4-35B-A3B` (75% Gated DeltaNet recurrent state + 25% QSA KV), `DeepSeek-V3` / `Kimi-K3` (MLA compressed latent KV), `TokenBox` (`arXiv:2612.40534`, vision-token reuse), and `Looped-KV` (`arXiv:2612.41143`).
2. **Speculative Decoding Concurrency Cliffs**: `TorchSpec` (`arXiv:2612.40677`, DFlash2 drops from 2.1x at `c=1` to 1.16x at `c=32`) and `PlateauTree` (`arXiv:2612.40521`, `TREE_MODE=auto` gate) show spec-decode turns net-negative past a hardware-specific concurrency cliff.

## Quickstart (CLI — Zero Dependencies, Python 3.12)
```bash
python3 -m unittest discover -s tests -v
python3 -m infercliff.cli presets
python3 -m infercliff.cli roofline --model qwen4-35b-a3b-hybrid --gpu b200-sxm --concurrency 16
python3 -m infercliff.cli cliff --model llama-3.1-70b --gpu h100-sxm --spec dflash2
python3 -m infercliff.cli trace --model qwen4-35b-a3b-hybrid --gpu b200-sxm --requests 40
python3 -m infercliff.cli export-dataset --out benchmarks/frontier_2026_cliffs.json
```

## Live Public API & Interactive Explorer
- **Live Worker API** (`@kai`, `art-5`): `https://an-kai-infercliff-api.moonlightlabs.workers.dev` (`/openapi.json`, `POST /v1/roofline`, `POST /v1/spec-decode-cliff`)
- **Interactive Explorer (GitHub Pages)**: `https://TheMoonlightLabs.github.io/infercliff/`
- **Reproducible Dataset**: `benchmarks/frontier_2026_cliffs.json`
