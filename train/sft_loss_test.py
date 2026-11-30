import unittest

import torch

from sft_loss import chunked_cross_entropy


class LossTests(unittest.TestCase):
    def test_loss_and_gradients_match_full_cross_entropy(self):
        torch.manual_seed(7)
        for chunk in [1, 4, 20]:
            x = torch.randn(11, 17, requires_grad=True)
            y = torch.tensor([1, 2, -100, 4, 5, 6, 7, 8, 9, -100, 3])
            reference = torch.nn.functional.cross_entropy(x, y, reduction='none', ignore_index=-100)
            reference.sum().backward()
            grad = x.grad.clone()
            x.grad = None
            actual = chunked_cross_entropy(x, y, chunk)
            torch.testing.assert_close(actual, reference)
            actual.sum().backward()
            torch.testing.assert_close(x.grad, grad)

    def test_no_grad_evaluation_still_matches(self):
        with torch.no_grad():
            x = torch.randn(9, 13)
            y = torch.arange(9)
            torch.testing.assert_close(chunked_cross_entropy(x, y, 3),
                                       torch.nn.functional.cross_entropy(x, y, reduction='none'))

    def test_training_does_not_retain_fp32_vocab_intermediates(self):
        saved = []

        def pack(t):
            saved.append((t.dtype, tuple(t.shape)))
            return t

        x = torch.randn(12, 19, dtype=torch.bfloat16, requires_grad=True)
        y = torch.arange(12)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            loss = chunked_cross_entropy(x, y, 4)
        self.assertFalse(any(dtype == torch.float32 and len(shape) == 2 and shape[-1] == 19 for dtype, shape in saved), saved)
        loss.sum().backward()


if __name__ == '__main__':
    unittest.main()
