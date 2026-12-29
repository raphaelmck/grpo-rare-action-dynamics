"""Summarize the raw CPU pilot files and check pairing, thresholds and censoring."""
import argparse
import csv
import json

import numpy as np

from paired_miss_pilot import HORIZON, KL_VALUES, PATHS, POST_HORIZON, RESULTS, SEED


def read_csv(stage, seed):
    suffix = "" if seed == SEED else f"_{seed}"
    with (RESULTS / f"miss_pilot_{stage}{suffix}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def times(rows, key):
    return np.array([int(r[key]) if r[key] else np.inf for r in rows])


def paired_difference(first, second):
    difference = second.astype(int) - first.astype(int)
    rng = np.random.default_rng(154)
    boot = rng.choice(difference, (10000, len(difference))).mean(axis=1)
    return np.round(100 * np.r_[difference.mean(), np.quantile(boot, [.025, .975])], 2)


def summarize(seed):
    pre = read_csv("discovery", seed)
    post = read_csv("establishment", seed)
    assert len(pre) == 2 * len(KL_VALUES) * PATHS
    assert len(post) == sum(bool(r["discovery"]) for r in pre) * len(KL_VALUES)
    print(f"Seed {seed}. Discovery counts at 120, 300 and 600 updates.")
    for model in ("tabular", "shared"):
        discovered = {}
        for k in KL_VALUES:
            cell = [r for r in pre if r["model"] == model and float(r["pre_kl"]) == k]
            cell.sort(key=lambda r: int(r["path"]))
            assert [int(r["path"]) for r in cell] == list(range(PATHS))
            event = times(cell, "discovery")
            assert np.all(times(cell, "first_sample") <= event)
            discovered[k] = event <= HORIZON
            print(model, k, [(event <= t).sum().item() for t in (120, 300, HORIZON)])
            ids = {r["path"]: r["discovery"] for r in cell if r["discovery"]}
            counts = []
            for post_k in KL_VALUES:
                arm = [r for r in post if r["model"] == model and float(r["pre_kl"]) == k
                       and float(r["post_kl"]) == post_k]
                assert len(arm) == len(ids) and {r["path"]: r["discovery"] for r in arm} == ids
                lo, mid, hi = (times(arm, f"confirmed_{v}") for v in ("05", "10", "20"))
                assert np.all(lo <= mid) and np.all(mid <= hi)
                counts.append((int((mid <= HORIZON).sum()), int((mid <= POST_HORIZON).sum())))
            print(f"  Sustained 10% by {HORIZON}/{POST_HORIZON}, post-KL in {KL_VALUES}: {counts}")
        print("  Paired discovery difference in pp (.1 minus .001), 95% path-bootstrap interval:",
              paired_difference(discovered[.001], discovered[.1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    summarize(parser.parse_args().seed)
    with (RESULTS / "detached_miss_endpoints.json").open() as f:
        archive = json.load(f)
    rows = archive["runs"]
    print(f"Archive: {archive['input_rows']} rows, {len(rows)} distinct runs")
    for cut in (.25, .4, .5, .6):
        mass = np.array([r["current_mass"] if cut == .5 else r["other_cutoffs"][str(cut)]["current"]
                         for r in rows])
        print("  Cutoff, endpoints above 1%, above 5%, maximum:",
              cut, int((mass >= .01).sum()), int((mass >= .05).sum()), mass.max())
