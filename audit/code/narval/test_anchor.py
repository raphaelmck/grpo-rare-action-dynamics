"""Regression tests for the reference-only intervention and prerecording rules."""
import copy
import unittest

import numpy as np
import torch

import anchor
import summarize_anchor as audit


class AnchorTest(unittest.TestCase):
    def test_references(self):
        p = torch.rand((100, 3), dtype=torch.float64, generator=torch.Generator().manual_seed(42))
        p /= p.sum(1, keepdim=True)
        initial = p.clone()
        for arm in "ABCD":
            cfg = anchor.condition("ABCD".index(arm))
            q = anchor.log_reference(p.log(), cfg["scale"]).exp()
            np.testing.assert_allclose(q.numpy(), audit.reference(p.numpy(), arm), atol=1e-13)
            torch.testing.assert_close(p, initial)
            torch.testing.assert_close(q[:, 2], p[:, 2])
            torch.testing.assert_close(q.sum(1), torch.ones_like(p[:, 0]))

    def test_step_and_restore(self):
        raw = torch.tensor([.90, .095, .005], dtype=torch.float64).log()
        p = torch.nn.Parameter(raw.clone())
        opt = torch.optim.AdamW([p], lr=1e-5, weight_decay=0.)
        for _ in range(199):
            opt.zero_grad()
            p.square().sum().backward()
            opt.step()
        def logits(idx):
            return p[None, :].repeat(len(idx), 1)
        start = p.detach().clone()
        state = copy.deepcopy(opt.state_dict())
        probe = anchor.fork({"p":p}, opt, logits, torch.tensor([1]), torch.arange(128),
                            raw, raw.new_tensor([0.,-1.7,.3]), 200)
        self.assertTrue(torch.equal(p, start))
        for k, v in opt.state_dict()["state"][0].items():
            self.assertTrue(torch.equal(v, state["state"][0][k]))
        pi = p.detach().softmax(0)
        panel = np.tile(pi.numpy(), (199,128,1))
        row = dict(step=200, prompt=1, train_probs=pi.tolist(), probe=probe)
        check = audit.probe_stats(row, 115001, raw.exp().numpy(), panel)
        h, f, m = pi.tolist()
        r = 7*f/h
        ratio = (h-m+r*(1-h+m))/(1+h-f+r*(1-h+f))
        self.assertAlmostEqual(check["diff_raw_miss"]/check["diff_raw_flag"], ratio, places=11)
        probe["B"]["kl_weights"][7] += .001
        with self.assertRaises(AssertionError):
            audit.probe_stats(row, 115001, raw.exp().numpy(), panel)

    def test_frozen_bounds(self):
        rows, probes = [], []
        for j, seed in enumerate(anchor.SEEDS):
            for arm, e, t in zip("ABCD", (2 if j<14 else 1, 1, 1, 0), (2200,2400,2400,2400)):
                rows.append(dict(seed=seed, anchor=arm, E=e, T=t, established=2200 if t<2400 else None,
                                 across_positions=None, realized600=0, gap600=0., flag600=0., miss600=0.,
                                 final_miss=0., final_correct=1., final_kl=0.))
            for step in (200,400,600):
                probes.append(dict(seed=seed, step=step, diff_flag=1., diff_miss=.5,
                                   diff_raw_flag=1., diff_raw_miss=.5))
        result = audit.analyze(rows, probes)[0]
        self.assertEqual(result["exposure_ties"], 6)
        self.assertTrue(result["primary"] and result["stronger"] and result["one_step"])
        rows[0]["E"] = 1
        for row in rows:
            if row["anchor"] == "C":
                row["T"] = 2200
        for p in probes:
            p["diff_flag"] = -1.
            p["diff_miss"] = -.5
        result = audit.analyze(rows, probes)[0]
        self.assertFalse(result["primary"] or result["stronger"] or result["one_step"])


if __name__ == "__main__":
    unittest.main()
