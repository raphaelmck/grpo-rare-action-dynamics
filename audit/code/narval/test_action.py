"""Small CPU regression tests for the action-specific k3 intervention."""
import math
import unittest

import numpy as np
import torch

import action
import mechanism
import summarize_action as audit


class ActionTest(unittest.TestCase):
    def test_gradients_and_endpoints(self):
        rng = torch.Generator().manual_seed(323)
        rewards = torch.tensor([0., -1.7, .3])
        for j in range(50):
            z = torch.randn(3, generator=rng)*1.2
            a = torch.randint(0, 3, (8,), generator=rng)
            b = torch.randint(0, 3, (8,), generator=rng)
            if j < 3:
                a.fill_(j)
            ref = torch.randn(3, generator=rng).log_softmax(0)
            for m in range(8):
                s = z.clone().requires_grad_()
                opt = torch.optim.AdamW([s], lr=1.e-5, weight_decay=0.)
                row = action.update(s, ref, a, b, rewards, m, opt)
                # Independent k3 score expansion using only the enabled samples.
                p = z.double().softmax(0)
                grad = torch.zeros_like(p)
                for k in b.tolist():
                    if m & (1 << k):
                        grad += .1 * (ref[k].double().exp()/p[k]-1) * (torch.eye(3)[k]-p)/8
                torch.testing.assert_close(torch.tensor(row["kl_gradient"]).double(), grad,
                                           atol=2e-6, rtol=3e-5)
                if m in (0, 7):
                    t = z.clone().requires_grad_()
                    original = torch.optim.AdamW([t], lr=1.e-5, weight_decay=0.)
                    mechanism.update(t, ref, a, b, rewards, .1 if m else 0., "k3", original, True)
                    self.assertTrue(torch.equal(s, t) and torch.equal(s.grad, t.grad))

    def test_factorial_interactions(self):
        # Correct-only effect 1, runner-only 2, extra 4 when both are enabled.
        x = np.array([[0., 1., 2., 7., 0., 1., 2., 7.]])
        diff = audit.differences(x)
        for name, value in (("only_runner", 2.), ("omit_runner", 6.), ("average_runner", 4.),
                            ("average_correct", 3.), ("omit_miss", 0.), ("full", 7.)):
            self.assertEqual(diff[name][0], value)

    def test_signs(self):
        for n in range(21):
            for positive in range(n+1):
                expected = sum(math.comb(n, k) for k in range(n+1)
                               if abs(2*k-n) >= abs(2*positive-n)) / (2**n)
                self.assertEqual(audit.sign_test(positive, n-positive), expected)


if __name__ == "__main__":
    unittest.main()
