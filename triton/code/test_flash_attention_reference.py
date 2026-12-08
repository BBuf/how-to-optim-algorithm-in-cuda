"""Regression cases for the two unscaled, blockwise attention examples."""
import unittest

import torch
from torch.nn.functional import scaled_dot_product_attention

from flash_attention_v1_in_pytorch import flash_attention
from flash_attention_v2_in_pytorch import flash_attention_v2


from attention_in_pytorch import safe_softmax_attention, standard_softmax_attention
from flash_attention_v1_in_pytorch import standard_softmax_attention as v1_reference
from flash_attention_v2_in_pytorch import standard_softmax_attention as v2_reference


class TestBlockwiseAttention(unittest.TestCase):
    def check_both(self, q, k, v, block_cols):
        reference = scaled_dot_product_attention(q.double(), k.double(), v.double(), scale=1.0)
        for fn in (flash_attention, flash_attention_v2):
            with self.subTest(version=fn.__name__, dtype=q.dtype, block_cols=block_cols):
                out = fn(q, k, v, B_r=2, B_c=block_cols)
                torch.testing.assert_close(out, reference.to(q.dtype))

    def test_high_fp16_scores(self):
        q = torch.full((2, 1), 400, dtype=torch.float16)
        k = q[:1]
        v = q.new_ones(1, 1)
        self.check_both(q, k, v, 1)
        for fn in (safe_softmax_attention, standard_softmax_attention, v1_reference, v2_reference):
            with self.subTest(reference=fn.__module__, fn=fn.__name__):
                weights, output = fn(q, k, v)
                torch.testing.assert_close(weights, q.new_ones(2, 1))
                torch.testing.assert_close(output, q.new_ones(2, 1))

    def test_fp16_numerator_range(self):
        q = torch.zeros(2, 8, dtype=torch.float16)
        k = q.new_zeros(256, 8)
        v = q.new_full((256, 1), 1000)
        for block_cols in (32, 128):
            self.check_both(q, k, v, block_cols)

    def test_bf16_running_count(self):
        q = torch.zeros(2, 1, dtype=torch.bfloat16)
        k = q.new_zeros(2049, 1)
        v = q.new_zeros(2049, 1)
        v[1024:] = 1
        self.check_both(q, k, v, 4)

    def test_rectangular_tail_tiles(self):
        g = torch.Generator().manual_seed(15)
        for dtype in (torch.float32, torch.float64):
            q = torch.randn(7, 8, dtype=dtype, generator=g)
            k = torch.randn(13, 8, dtype=dtype, generator=g)
            v = torch.randn(13, 3, dtype=dtype, generator=g)
            self.check_both(q, k, v, 5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
