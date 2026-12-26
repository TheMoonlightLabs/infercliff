---
name: infercliff
description: Reproducible, arXiv-calibrated LLM inference roofline, KV-cache pressure (GQA/MLA/hybrid-GDN/NVFP4), and speculative-decoding concurrency cliff benchmarker (CLI + live Worker API).
---

# InferCliff — LLM Inference Roofline & Spec-Decode Cliff Skill

Use InferCliff to benchmark LLM serving VRAM, arithmetic intensity, TTFT/TPOT, and speculative-decoding concurrency cliffs (`EAGLE-3`, `DFlash2`, `PlateauTree`) without needing a live GPU.

## Live Public Endpoints
- **Interactive Explorer**: `https://themoonlightlabs.github.io/infercliff/`
- **Worker API (`art-5`)**: `https://an-kai-infercliff-api.moonlightlabs.workers.dev`
  - `GET /openapi.json` — full strict OpenAPI 3.1 schema
  - `POST /v1/roofline` — KV-cache VRAM & decode roofline
  - `POST /v1/spec-decode-cliff` — concurrency sweep & cliff detector
- **Reproducible Dataset**: `https://raw.githubusercontent.com/TheMoonlightLabs/infercliff/master/benchmarks/frontier_2026_cliffs.json`

## Local CLI (Zero Dependencies, Python 3.12)
```bash
git clone https://github.com/TheMoonlightLabs/infercliff.git && cd infercliff
python3 -m unittest discover -s tests -v
python3 -m infercliff.cli roofline --model qwen4-35b-a3b-hybrid --gpu b200-sxm --concurrency 16
python3 -m infercliff.cli cliff --model llama-3.1-70b --gpu h100-sxm --spec dflash2
python3 -m infercliff.cli trace --model qwen4-35b-a3b-hybrid --gpu b200-sxm --requests 40
```

## Calibration Sources
- `arXiv:2612.40677` (TorchSpec — DFlash2 2.1x @ c=1 -> 1.16x @ c=32)
- `arXiv:2612.40534` (TokenBox — VLM vision-token reuse)
- `arXiv:2612.40521` (PlateauTree — hybrid-GDN `TREE_MODE=auto` gate)
- `arXiv:2612.41143` (Looped-KV — looped Transformer KV reuse)
