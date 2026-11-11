"""GPU-only candidate correctness; no model loading or model integration."""

import unittest

import torch
import torch.nn.functional as F


CUDA = torch.cuda.is_available()
TOLERANCES = {
    torch.float32: dict(rtol=1e-5, atol=2e-6),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=2e-2, atol=2e-2),
}


@unittest.skipUnless(CUDA, "CUDA unavailable: independent Triton GPU correctness tests skipped")
class TritonSiluMulTests(unittest.TestCase):
    def check(self, x):
        from experiments.triton_silu_mul import fused_silu_mul
        gate, up = x.chunk(2, -1)
        reference = F.silu(gate) * up
        result = fused_silu_mul(x)
        self.assertEqual(result.shape, (x.shape[0], x.shape[1] // 2))
        self.assertEqual(result.dtype, x.dtype)
        self.assertEqual(result.device, x.device)
        self.assertTrue(result.is_contiguous())
        self.assertTrue(torch.isfinite(result).all().item())
        torch.testing.assert_close(result, reference, **TOLERANCES[x.dtype])
        # Statistics are computed from every output, including the masked tail.
        error = (result.double() - reference.double()).abs()
        if error.numel():
            self.assertGreaterEqual(error.max().item(), error.mean().item())
            self.assertGreaterEqual(error.square().mean().sqrt().item(), error.mean().item() - 1e-12)

    def test_every_output_written_not_only_n_rows(self):
        self.check(torch.ones((4, 6144), device="cuda", dtype=torch.float32))

    def test_shape_dtype_grid_random_and_large_signed_values(self):
        for dtype in TOLERANCES:
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                self.skipTest("BF16 unsupported by this CUDA device")
            for n in (1, 4, 16, 64, 256):
                for d in (3072, 3073, 17):
                    with self.subTest(dtype=dtype, n=n, d=d, pattern="normal"):
                        generator = torch.Generator(device="cuda").manual_seed(20261109 + n + d)
                        self.check(torch.randn((n, 2*d), device="cuda", dtype=dtype, generator=generator)*2)
                    with self.subTest(dtype=dtype, n=n, d=d, pattern="signed_edge"):
                        values = torch.tensor([-100., -40., -12., -2., -1e-4, -0., 0.,
                                               1e-4, 2., 12., 40., 100.], device="cuda", dtype=dtype)
                        index = torch.arange(n*2*d, device="cuda")
                        self.check(values[index % len(values)].reshape(n, 2*d))

    def test_zero_gate_and_zero_up(self):
        for dtype in TOLERANCES:
            for zero_gate in (True, False):
                x = torch.full((4, 2*17), 3., dtype=dtype, device="cuda")
                x[:, :17] = 0 if zero_gate else 3
                x[:, 17:] = 3 if zero_gate else 0
                self.check(x)

    def test_empty_tensor_and_non_power_of_two_tail(self):
        for shape in ((0, 34), (4, 0), (1, 2), (1, 66), (4, 202)):
            self.check(torch.ones(shape, dtype=torch.float32, device="cuda"))

    def test_reject_invalid_contract(self):
        from experiments.triton_silu_mul import fused_silu_mul
        for x in (torch.ones((2, 5), device="cuda"), torch.ones((2, 2, 4), device="cuda"),
                  torch.ones((4, 8), device="cuda").t(),
                  torch.ones((2, 8), device="cuda", dtype=torch.int32),
                  torch.ones((2, 8), device="cuda", dtype=torch.float64)):
            with self.subTest(shape=x.shape, dtype=x.dtype), self.assertRaises((ValueError, TypeError)):
                fused_silu_mul(x)
        with self.assertRaises(ValueError):
            fused_silu_mul(torch.ones((2, 8), device="cuda", requires_grad=True))


class SiluMulCpuContractTests(unittest.TestCase):
    def test_cpu_input_is_explicitly_rejected(self):
        from experiments.triton_silu_mul import fused_silu_mul
        with self.assertRaises(ValueError):
            fused_silu_mul(torch.ones(2, 8))

    def test_non_tensor_input_is_explicitly_rejected(self):
        from experiments.triton_silu_mul import fused_silu_mul
        with self.assertRaises(TypeError):
            fused_silu_mul([[1., 2.]])


if __name__ == "__main__":
    unittest.main()
