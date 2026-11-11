"""Finite candidate grid correctness, never a Qwen3 model substitution."""

import unittest

import torch
import torch.nn.functional as F

from experiments.bench_silu_mul import TOLERANCES, DTYPES, inputs


class TuningConfigTests(unittest.TestCase):
    def test_finite_exact_config_grid(self):
        from experiments.triton_silu_mul_tuned import CONFIGS, validate_config
        self.assertEqual(len(CONFIGS), 16)
        self.assertEqual(len(set(CONFIGS)), 16)
        for config in CONFIGS:
            validate_config(*config)
        for config in (("row", 255, 4), ("row", 256, 2), ("other", 256, 4),
                       ("row", 256., 4), ("row", True, 4), ("row", 256, 4.)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_config(*config)

    def test_cpu_and_non_tensor_rejected(self):
        from experiments.triton_silu_mul_tuned import fused_silu_mul_candidate
        with self.assertRaises(ValueError):
            fused_silu_mul_candidate(torch.ones(2, 8))
        with self.assertRaises(TypeError):
            fused_silu_mul_candidate([[1., 2.]])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable: tuning candidate GPU tests skipped")
class TuningKernelTests(unittest.TestCase):
    def test_all_candidates_all_shapes_dtypes_and_patterns(self):
        from experiments.triton_silu_mul_tuned import CONFIGS, fused_silu_mul_candidate
        for n in (1, 4, 16, 44, 64, 256):
            for d in (17, 3072, 3073):
                for label, dtype in DTYPES.items():
                    for pattern in ("normal", "signed_edge"):
                        x = inputs(n, d, dtype, 20261109+n+d, pattern)
                        gate, up = x.chunk(2, -1)
                        expected = F.silu(gate)*up
                        for layout, block, warps in CONFIGS:
                            with self.subTest(n=n, d=d, dtype=label, pattern=pattern,
                                              layout=layout, block=block, warps=warps):
                                actual = fused_silu_mul_candidate(x, layout=layout,
                                    block_size=block, num_warps=warps)
                                self.assertEqual(actual.shape, (n, d))
                                self.assertEqual(actual.dtype, dtype)
                                self.assertEqual(actual.device, x.device)
                                self.assertTrue(actual.is_contiguous())
                                torch.testing.assert_close(actual, expected, **TOLERANCES[label])

    def test_empty_and_zero_values(self):
        from experiments.triton_silu_mul_tuned import CONFIGS, fused_silu_mul_candidate
        for shape in ((0, 6144), (4, 0), (1, 2), (1, 66)):
            for dtype in DTYPES.values():
                x = torch.zeros(shape, device="cuda", dtype=dtype)
                for layout, block, warps in CONFIGS:
                    with self.subTest(shape=shape, dtype=dtype, config=(layout, block, warps)):
                        out = fused_silu_mul_candidate(x, layout=layout, block_size=block, num_warps=warps)
                        self.assertEqual(out.shape, (shape[0], shape[1]//2))
                        self.assertEqual(out.dtype, dtype)
                        self.assertEqual(out.numel(), shape[0]*(shape[1]//2))
                        self.assertEqual(torch.count_nonzero(out).item(), 0)

    def test_flat_256_4_equals_original_candidate(self):
        from experiments.triton_silu_mul import fused_silu_mul
        from experiments.triton_silu_mul_tuned import fused_silu_mul_candidate
        for dtype in DTYPES.values():
            x = inputs(44, 3073, dtype, 20261109, "normal")
            actual = fused_silu_mul_candidate(x, layout="flat", block_size=256, num_warps=4)
            torch.testing.assert_close(actual, fused_silu_mul(x), rtol=0, atol=0)

    def test_invalid_input_contract_unchanged(self):
        from experiments.triton_silu_mul_tuned import fused_silu_mul_candidate
        for x in (torch.ones((3, 7), device="cuda"), torch.ones((2, 2, 4), device="cuda"),
                  torch.ones((4, 8), device="cuda").t(),
                  torch.ones((4, 8), device="cuda", dtype=torch.int32),
                  torch.ones((4, 8), device="cuda", dtype=torch.float64),
                  torch.ones((4, 8), device="cuda", requires_grad=True)):
            with self.subTest(shape=x.shape, dtype=x.dtype), self.assertRaises((TypeError, ValueError)):
                fused_silu_mul_candidate(x)


if __name__ == "__main__":
    unittest.main()
