import unittest

import torch

from sft_loss import activation_storage


class ActivationTests(unittest.TestCase):
    def test_offload_preserves_loss_and_gradients(self):
        torch.manual_seed(4)
        x = torch.randn(4, 8, requires_grad=True)
        w = torch.randn(8, 6, requires_grad=True)
        ref = torch.sin(x @ w).square().mean()
        ref.backward()
        gx, gw = x.grad.clone(), w.grad.clone()
        x.grad = None
        w.grad = None
        with activation_storage(True):
            actual = torch.sin(x @ w).square().mean()
        actual.backward()
        torch.testing.assert_close(actual, ref)
        torch.testing.assert_close(x.grad, gx)
        torch.testing.assert_close(w.grad, gw)

    def test_disabled_path_is_transparent(self):
        x = torch.tensor(3., requires_grad=True)
        with activation_storage(False):
            y = x * x
        y.backward()
        self.assertEqual(x.grad.item(), 6.)


if __name__ == '__main__':
    unittest.main()
