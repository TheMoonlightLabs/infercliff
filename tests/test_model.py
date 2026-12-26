import unittest
from infercliff.model import (
    HardwareSpec,
    ModelSpec,
    compute_roofline,
    compute_spec_decode_cliff,
)



class TestInferCliff(unittest.TestCase):
    def setUp(self):
        self.llama70b = ModelSpec(
            name="llama3-70b",
            params_b=70.0,
            num_layers=80,
            num_kv_heads=8,
            head_dim=128,
            kv_dtype="fp8",
            weight_bytes_per_param=1.0,
        )
        self.h100 = HardwareSpec(
            name="H100-80GB",
            vram_gb=80.0,
            mem_bw_gbps=3350.0,
            tflops_fp16=989.0,
        )

    def test_roofline_fits_and_memory_bound(self):
        res = compute_roofline(self.llama70b, self.h100, seq_len=4096, concurrency=1)
        self.assertTrue(res.fits_in_vram)
        self.assertEqual(res.bottleneck, "memory_bandwidth")
        self.assertGreater(res.estimated_tok_s, 0)
        self.assertGreater(res.max_concurrency, 1)

    def test_nvfp4_halves_kv_cache(self):
        fp8 = compute_roofline(self.llama70b, self.h100, seq_len=4096, concurrency=4)
        nvfp4_model = ModelSpec(
            name="llama3-70b-nvfp4",
            params_b=70.0,
            num_layers=80,
            num_kv_heads=8,
            head_dim=128,
            kv_dtype="nvfp4",
            weight_bytes_per_param=1.0,
        )
        nvfp4 = compute_roofline(nvfp4_model, self.h100, seq_len=4096, concurrency=4)
        self.assertAlmostEqual(nvfp4.kv_per_token_kb, fp8.kv_per_token_kb / 2.0, places=2)

    def test_spec_decode_cliff_detected(self):
        res = compute_spec_decode_cliff(self.llama70b, self.h100, alpha=0.7, draft_k=4)
        self.assertIsNotNone(res.cliff_concurrency)
        self.assertGreater(res.points[0]["speedup"], 1.0)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            compute_roofline(self.llama70b, self.h100, seq_len=0)
        with self.assertRaises(ValueError):
            compute_spec_decode_cliff(self.llama70b, self.h100, alpha=1.5)


if __name__ == "__main__":
    unittest.main()
