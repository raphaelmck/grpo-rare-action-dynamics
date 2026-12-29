"""Check uncertain endpoints, matched analysis and both sets of frozen inputs."""
import copy
from pathlib import Path
import unittest

import numpy as np

import anchor
import copy_anchor
import copy_task
import summarize_anchor as study
import summarize_copy_anchor as transfer


RESULTS = Path(__file__).resolve().parents[2]/"results"


class CopyAnchorTest(unittest.TestCase):
    def test_seed_plan(self):
        self.assertTrue(set(copy_anchor.SEEDS).isdisjoint(copy_task.SEEDS+anchor.SEEDS))
        for i in range(80):
            c = copy_anchor.condition(i)
            self.assertEqual(c["seed"],126001+10*(i//4))
            self.assertEqual(c["temperature"],3.)
            self.assertFalse({"mask","arm","odds_multiplier"}.intersection(c))
            for key in ("anchor","kappa","scale","competitor"):
                self.assertEqual(c[key],anchor.condition(i)[key])

    def test_panels(self):
        src, pos = transfer.baseline_data(RESULTS/"narval-transfer1/transfer-data.tar.gz")
        observed = transfer.endpoint(src,src,pos)
        self.assertAlmostEqual(observed["start_miss"],.029084699065208497)
        for field in ("targets","start","end"):
            changed = copy.deepcopy(src)
            changed[field].pop()
            with self.assertRaises(AssertionError):
                transfer.endpoint(changed,src,pos)

    def test_censored_and_skewed(self):
        rows, extra, probes = [], [], []
        for i in range(80):
            c = copy_anchor.condition(i)
            v = .9 if i==0 else (.001 if i%4==0 else .002)
            rows.append(dict(**c, E=2 if i%4==0 else 1, T=2400, established=None,
                             across_positions=None, discovery=None, realized600=1, gap600=0.,
                             flag600=.1, miss600=.01, final_miss=v, final_correct=1-v, final_kl=0.))
            extra.append(dict(**c, end_miss=v))
            if i%4==0:
                for t in (200,400,600):
                    probes.append(dict(seed=c["seed"],step=t,diff_flag=0.,diff_miss=1.,
                                       diff_raw_flag=1.,diff_raw_miss=.5,A_flag=0.,B_flag=0.,
                                       A_miss=1.,B_miss=0.))
        tests,pairs,_,_,ratios = study.analyze(rows,probes,ids=copy_anchor.SEEDS,
                                               bootstrap=transfer.BOOTSTRAP)
        self.assertEqual(tests["exposure_wins"],20)
        self.assertEqual(tests["delay_B_minus_A"]["ties"],20)
        self.assertFalse(tests["stronger"] or tests["primary"] or tests["one_step"])
        self.assertIsNone(ratios[0]["ratio"])
        self.assertEqual(ratios[0]["denominator_zero"],100000)
        diag = study.diagnostics(rows, probes, pairs)
        self.assertIsNone(diag["first_establishment"])
        self.assertEqual(diag["same_discovery_AB"],0)
        self.assertIsNone(diag["adam_leave_one_seed_out_range"])
        _, diffs = transfer.panel_stats(rows, extra)
        for d in (diffs[0],diffs[6]):
            self.assertEqual(d["contrast"],"A-B")
            self.assertAlmostEqual(d["median"],-.001)
            self.assertGreater(d["mean"],0.)
            self.assertEqual(d["positive"],1)
        extra.reverse()
        with self.assertRaises(AssertionError):
            transfer.panel_stats(rows,extra)


if __name__ == "__main__":
    unittest.main()
