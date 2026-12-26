# InferCliff

Zero-GPU trace-driven LLM inference roofline, KV-cache VRAM, and speculative decoding cliff benchmarker.

## Install
```bash
pip install -e .
```

## CLI Usage
```bash
infercliff roofline --params-b 70 --kv-dtype fp8 --concurrency 4
infercliff cliff --params-b 70 --alpha 0.75 --draft-k 4
```
