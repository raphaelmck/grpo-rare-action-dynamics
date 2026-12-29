"""CPU tests for the frozen long-horizon intervention and the analysis gate."""
import argparse
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import pilot
import summarize_onpolicy as audit


class OnPolicyTest(unittest.TestCase):
    def test_allocation_and_replay(self):
        old = set(pilot.REPLICATION_SEEDS+pilot.SEEDS+(63071,))
        self.assertFalse(set(pilot.ONPOLICY_SEEDS) & old)
        for i in range(60):
            cfg = pilot.onpolicy_condition(i)
            self.assertEqual(cfg["seed"], 93001+10*(i//3))
            self.assertEqual(cfg["mask"], (7, 5, 0)[i%3])
            self.assertEqual(cfg["kappa"], (.1, .1, 0.)[i%3])
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", SLURM_JOB_ID="cpu"), \
                patch("torch.cuda.get_device_name", return_value="cpu"), contextlib.redirect_stdout(io.StringIO()):
            for i, arm in enumerate(("full", "omit", "zero")):
                cfg = pilot.onpolicy_condition(i)
                out = Path(tmp)/str(i)
                out.mkdir()
                args = argparse.Namespace(steps=100, out=out)
                # Shared trainable logits ensure nonzero weights even on unseen prompts.
                model = torch.nn.Embedding(1, 3)
                model.weight.data.zero_()
                logits = lambda idx: model(torch.zeros_like(idx))
                opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=0.)
                raw = torch.zeros((384, 3))
                pilot.run(args, cfg, model, opt, logits, torch.arange(256), torch.arange(256,384), raw)
                hist = json.loads((out/"run.json").read_text())["history"]
                probs = np.array([r["train_probs"] for r in hist])
                prompts, u = pilot.schedule(cfg["seed"], 100)
                draws = (np.array(u)[:, :, None] >= probs.cumsum(1)[:, None, :2]).sum(2)
                np.testing.assert_array_equal(draws, [r["draws"] for r in hist])
                self.assertEqual(prompts, [r["prompt"] for r in hist])
                ref = np.full((384, 3), 1/3)
                audit.check_gradients(hist, ref, arm)
                self.assertTrue((draws == 1).any())
                if i == 1:
                    with self.assertRaises(AssertionError):
                        audit.check_gradients(hist, ref, "full")
                hist[3]["kl_weights"][0] += .01
                with self.assertRaises(AssertionError):
                    audit.check_gradients(hist, ref, arm)

    def test_exact_and_gate(self):
        for n in range(21):
            for a in range(n+1):
                expected = sum(math.comb(n, k) for k in range(n+1)
                               if abs(2*k-n) >= abs(2*a-n))/2**n
                self.assertEqual(audit.exact_p(a, n-a), expected)
        for counts, gate in [((17, 0, 0), True), ((17, 16, 0), False), ((0, 17, 0), False)]:
            summaries = []
            for j, seed in enumerate(pilot.ONPOLICY_SEEDS):
                for i, arm in enumerate(audit.ARMS):
                    summaries.append(dict(condition=arm, seed=seed, established=2400 if j < counts[i] else None,
                                          across_positions=None, gap600=float(i)))
            ctr, pairs = audit.compare(summaries)
            self.assertEqual(ctr[0]["supported"], gate)
            self.assertEqual(ctr[1]["exact_p"] is not None, gate)
            self.assertEqual(ctr[0]["difference"], (counts[0]-counts[1])/20)
            self.assertEqual(ctr[0]["saving"], 0)
            self.assertTrue(all(row["exact_p"] is None for row in ctr[2:]))
            self.assertEqual(len(pairs), 120)

    def test_streak(self):
        self.assertIsNone(audit.streak([True]*19+[False]+[True]*19))
        self.assertEqual(audit.streak([False]*2380+[True]*20), 2400)
        self.assertEqual(audit.streak([True]*21), 20)


if __name__ == "__main__":
    unittest.main()
