"""CPU-only tests for ROCm/SageAttention backend selection in vecshape.models.attention."""

import unittest
from unittest.mock import patch

import torch

from vecshape.models import attention as attn


class AttentionBackendTests(unittest.TestCase):
    def setUp(self):
        attn.stats(reset=True)
        attn._rejected.clear()

    def test_explicit_sage_calls_nhd_layout_and_preserves_shape(self):
        calls = []

        def fake_sage(q, k, v):
            calls.append((tuple(q.shape), tuple(k.shape), q.dtype))
            return torch.zeros_like(q)

        q = torch.randn(2, 7, 3, 64, dtype=torch.float32)
        k = torch.randn(2, 5, 3, 64, dtype=torch.float32)
        v = torch.randn(2, 5, 3, 64, dtype=torch.float32)
        with patch.object(attn, "_sage_unsupported", return_value=None), \
                patch.object(attn, "_sage", side_effect=fake_sage), \
                attn.use_backend("sage"):
            out = attn.attention(q, k, v)
        self.assertEqual(tuple(out.shape), tuple(q.shape))
        self.assertEqual(calls, [((2, 7, 3, 64), (2, 5, 3, 64), torch.float32)])
        self.assertEqual(attn.stats(), {"sage": 1})

    def test_explicit_sage_is_strict_on_missing_package(self):
        q = torch.randn(1, 4, 2, 64, dtype=torch.float32)
        with patch.object(attn, "_sage_unsupported", return_value=None), \
                patch.object(attn, "_sage", side_effect=attn.SageUnavailable("not installed")), \
                attn.use_backend("sage"):
            with self.assertRaises(attn.SageUnavailable):
                attn.attention(q, q, q)

    def test_explicit_sage_rejects_unsupported_configuration(self):
        q = torch.randn(1, 4, 2, 64, dtype=torch.float32)
        with attn.use_backend("sage"):
            with self.assertRaises(attn.SageUnavailable):
                attn.attention(q, q, q)  # CPU tensors are unsupported

    def test_auto_on_rocm_prefers_sage_when_installed(self):
        calls = []
        q = torch.randn(1, 4, 2, 64, dtype=torch.float32)
        with patch.object(attn, "is_rocm", return_value=True), \
                patch.object(attn, "_sage_installed", return_value=True), \
                patch.object(attn, "_sage_unsupported", return_value=None), \
                patch.object(attn, "_sage", side_effect=lambda a, b, c: calls.append(1) or torch.zeros_like(a)), \
                attn.use_backend("auto"):
            out = attn.attention(q, q, q)
        self.assertEqual(tuple(out.shape), tuple(q.shape))
        self.assertEqual(len(calls), 1)
        self.assertEqual(attn.stats(), {"sage": 1})

    def test_auto_on_rocm_falls_back_to_sdpa_without_sage(self):
        q = torch.randn(1, 4, 2, 64, dtype=torch.float32)
        with patch.object(attn, "is_rocm", return_value=True), \
                patch.object(attn, "_sage_installed", return_value=False), \
                attn.use_backend("auto"):
            out = attn.attention(q, q, q)
        self.assertEqual(tuple(out.shape), tuple(q.shape))
        self.assertEqual(attn.stats(), {"sdpa": 1})

    def test_auto_propagates_sage_runtime_errors_without_silent_fallback(self):
        q = torch.randn(1, 4, 2, 64, dtype=torch.float32)
        with patch.object(attn, "is_rocm", return_value=True), \
                patch.object(attn, "_sage_installed", return_value=True), \
                patch.object(attn, "_sage_unsupported", return_value=None), \
                patch.object(attn, "_sage", side_effect=RuntimeError("kernel exploded")), \
                attn.use_backend("auto"):
            with self.assertRaisesRegex(RuntimeError, "kernel exploded"):
                attn.attention(q, q, q)


if __name__ == "__main__":
    unittest.main()
