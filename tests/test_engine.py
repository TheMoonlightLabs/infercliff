"""Unit tests for InferCliff analytical roofline, KV-cache, spec-decode cliff, and trace simulator."""

import json
import subprocess
import sys
import unittest

from infercliff import (
    compute_roofline,
    export_frontier_dataset,
    find_spec_decode_cliff,
    generate_synthetic_trace,
    simulate_trace,
)


class TestInferCliffEngine(unittest.TestCase):
    def test_qwen4_hybrid_gdn_nvfp4_fits_single_h100_and_b200(self):
        res_h100 = compute_roofline(model="qwen4-35b-a3b-hybrid", gpu="h100-sxm", concurrency=16)
        res_b200 = compute_roofline(model="qwen4-35b-a3b-hybrid", gpu="b200-sxm", concurrency=16)
        self.assertTrue(res_h100["fits_in_vram"])
        self.assertTrue(res_b200["fits_in_vram"])
        self.assertAlmostEqual(res_h100["weights_gb"], 17.5, places=1)
        self.assertGreater(res_b200["estimated_tok_s"], res_h100["estimated_tok_s"])
        self.assertGreater(res_h100["gdn_state_gb"], 0.0)

    def test_mla_kv_smaller_than_gqa_per_token(self):
        gqa = compute_roofline(model="llama-3.1-70b", gpu="h100-sxm", concurrency=8, kv_dtype="fp8")
        mla = compute_roofline(model="deepseek-v3-671b", gpu="b200-sxm", concurrency=8, kv_dtype="fp8", tp_size=4)
        self.assertLess(mla["kv_per_token_kb"], gqa["kv_per_token_kb"])

    def test_prefix_and_vision_token_reuse_reduce_kv_vram(self):
        base = compute_roofline(model="llama-3.1-70b", gpu="h100-sxm", concurrency=16)
        cached = compute_roofline(
            model="llama-3.1-70b",
            gpu="h100-sxm",
            concurrency=16,
            prefix_hit_ratio=0.75,
            vision_token_reuse_ratio=0.5,
        )
        self.assertLess(cached["kv_total_gb"], base["kv_total_gb"])
        self.assertLess(cached["ttft_ms"], base["ttft_ms"])

    def test_spec_decode_cliff_monotonic_decline(self):
        cliff = find_spec_decode_cliff(model="llama-3.1-70b", gpu="h100-sxm", spec_profile="dflash2")
        self.assertIsNotNone(cliff["cliff_concurrency"])
        speedups = [p["speedup"] for p in cliff["points"]]
        # Speedup at c=1 must be > 1.5x and strictly greater than speedup at c=64
        self.assertGreater(speedups[0], 1.5)
        self.assertGreater(speedups[0], speedups[-1])

    def test_trace_simulation_deterministic(self):
        trace = generate_synthetic_trace(num_requests=30, seed=7)
        r1 = simulate_trace(trace, model="qwen4-35b-a3b-hybrid", gpu="b200-sxm", spec_profile="dflash2")
        r2 = simulate_trace(trace, model="qwen4-35b-a3b-hybrid", gpu="b200-sxm", spec_profile="dflash2")
        self.assertEqual(r1, r2)
        self.assertIn(r1["recommended_spec_mode"], ("on", "off", "auto"))
        self.assertGreaterEqual(r1["p95_ttft_ms"], r1["p50_ttft_ms"])

    def test_export_dataset_and_cli(self):
        ds = export_frontier_dataset()
        self.assertEqual(ds["schema_version"], "infercliff.dataset.v1")
        self.assertGreaterEqual(len(ds["benchmarks"]), 7)
        proc = subprocess.run(
            [sys.executable, "-m", "infercliff.cli", "cliff", "--model", "qwen4-35b-a3b-hybrid", "--gpu", "b200-sxm"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertIn("cliff_concurrency", parsed)


if __name__ == "__main__":
    unittest.main()
