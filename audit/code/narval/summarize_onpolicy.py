"""Audit the fresh on-policy run archive and score the frozen paired comparisons."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import tarfile
import tempfile

import matplotlib.pyplot as plt
import numpy as np

from pilot import GROUP, ONPOLICY_SEEDS, onpolicy_condition
from summarize_pilot import HORIZON, REPORT, load_run, write_csv


ARMS = ("full", "omit", "zero")
BASELINE = "6fde53118fb8357ad77096743606b4a4d23022859cd7b7181cf50a628a182248"


@contextmanager
def seekable(path):
    # Re-read individual panels without repeatedly decompressing the whole archive.
    with tempfile.TemporaryFile() as temp:
        with gzip.open(path, "rb") as src:
            shutil.copyfileobj(src, temp)
        temp.seek(0)
        with tarfile.open(fileobj=temp, mode="r:") as arc:
            yield arc


def streak(above):
    n = 0
    for t, good in enumerate(above, 1):
        n = n+1 if good else 0
        if n == 20:
            return t
    return None


def check_gradients(rows, ref, arm):
    def series(name):
        return np.asarray([r[name] for r in rows])
    p, draws = series("train_probs"), series("draws")
    np.testing.assert_array_equal(series("natural"), draws)
    q = ref[series("prompt")]
    np.testing.assert_allclose(p[0], q[0], atol=1e-6)
    assert (p > 0).all() and np.isfinite(p).all()
    selected = np.take_along_axis(q/p, draws, axis=1)
    weights = .1*(selected-1.)
    if arm == "omit":
        weights[draws == 1] = 0.
        assert (series("kl_weights")[draws == 1] == 0.).all()
    elif arm == "zero":
        weights.fill(0.)
        assert (series("kl_weights") == 0.).all()
    else:
        assert arm == "full"
    np.testing.assert_allclose(series("kl_weights"), weights, rtol=2e-5, atol=2e-6)
    rewards = np.array([0., -1.7, .3])[draws]
    adv = (rewards-rewards.mean(1, keepdims=True))/(rewards.std(1, ddof=1, keepdims=True)+1.e-4)
    np.testing.assert_allclose(series("advantages"), adv, atol=3e-6)
    score = (draws[:, :, None] == np.arange(3)) - p[:, None, :]
    for key, coeff in (("reward_gradient", adv), ("kl_gradient", weights)):
        expected = (score*coeff[:, :, None]).mean(1)
        np.testing.assert_allclose(series(key), expected, rtol=3e-5, atol=3e-6)
    return np.cumsum(np.column_stack([GROUP*p[:, 1], (draws == 1).sum(1)]), axis=0)


def replay(path, replication):
    with replication.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == BASELINE
    with tarfile.open(replication, "r|gz") as src:
        for member in src:
            if member.name == "results/0/prompts.json":
                frozen = json.load(src.extractfile(member))
                break
        else:
            raise ValueError("missing frozen prompt list")
    ref = np.array([r["initial_probabilities"] for r in frozen])
    assert abs(ref[:256, 2].mean()-.005) < 1.e-6
    return replay_frozen(path, frozen, onpolicy_condition, ONPOLICY_SEEDS)


def replay_frozen(path, frozen, configure, seeds):
    ref = np.array([r["initial_probabilities"] for r in frozen])
    letters = np.array([r["role_to_letter"][2] for r in frozen[256:]])
    results = []
    with seekable(path) as arc:
        assert len([m for m in arc if m.name.endswith("/run.json")]) == 3*len(seeds)
        for i in range(3*len(seeds)):
            root = f"results/{i}/"
            raw = json.load(arc.extractfile(root+"run.json"))
            assert "2g.10gb" in raw["gpu"]
            assert json.load(arc.extractfile(root+"prompts.json")) == frozen
            summary, ev, kl, _, exposure = load_run(arc, i, configure)
            arm = ARMS[i%3]
            assert summary["condition"] == arm and summary["seed"] == seeds[i//3]
            assert summary["mask"] == (7, 5, 0)[i%3] and summary["kappa"] == (.1, .1, 0.)[i%3]
            rows = raw["history"]
            runner = check_gradients(rows, ref, arm)
            if i%3 == 0:
                full = rows
            elif i%3 == 1:
                # Causal control before any runner-up term can act.
                for left, right in zip(full, rows, strict=True):
                    assert left["train_probs"] == right["train_probs"] and left["draws"] == right["draws"]
                    if 1 in left["draws"]:
                        break
                    assert left["eval_probs"] == right["eval_probs"]
            else:
                assert full[0]["train_probs"] == rows[0]["train_probs"]
            panel = np.frombuffer(arc.extractfile(root+"panel.f32").read(), dtype="<f4")
            panel = panel.reshape(HORIZON, 128, 3).astype(float)
            assert np.isfinite(panel).all() and (panel >= 0).all()
            np.testing.assert_allclose(panel.sum(2), 1., atol=1e-6)
            np.testing.assert_allclose(panel.mean(1), ev, atol=2.e-6)
            actual_kl = (panel*np.log(np.maximum(panel, 1.e-300)/ref[256:])).sum(2).mean(1)
            np.testing.assert_allclose(actual_kl, kl, atol=2.e-6, rtol=1.e-5)
            assert streak(panel[:, :, 2].mean(1) >= .1) == summary["established"]
            weakest = np.min([panel[:, letters==k, 2].mean(1) for k in range(3)], axis=0)
            assert streak(weakest >= .5) == summary["across_positions"]
            assert (panel[599, :, (0, 2)] > 0).all()
            gap = np.log(panel[599, :, 2]/panel[599, :, 0]).mean()
            below = np.flatnonzero(ev[:, 2] < .1)
            summary.update(gap600=gap, eval_start=ref[256:, 2].mean(),
                           first_crossing=next((t for t, p in enumerate(ev[:, 2], 1) if p >= .1), None),
                           final_streak=int(HORIZON-1-below[-1]) if below.size else HORIZON,
                           first_runner=next((r["step"] for r in rows if 1 in r["draws"]), None))
            results.append((summary, ev, kl, exposure, runner))
    assert len({r[0]["job"] for r in results}) == len(results)
    return results


def exact_p(a, b):
    n = a+b
    return min(1., 2*sum(math.comb(n, k) for k in range(min(a, b)+1))/2**n)


def compare(summaries, seeds=ONPOLICY_SEEDS, bootstrap_seed=93000):
    assert len(summaries) == 3*len(seeds) and len(seeds) == 20
    for i, r in enumerate(summaries):
        assert (r["seed"], r["condition"]) == (seeds[i//3], ARMS[i%3])
    idx = np.random.default_rng(bootstrap_seed).integers(0, 20, size=(100000, 20))
    def stats(values, name):
        lo, hi = np.quantile(values[idx].mean(1), [.025, .975])
        return {name: values.mean(), name+"_low": lo, name+"_high": hi}
    gap = np.array([s["gap600"] for s in summaries]).reshape(20, 3)
    contrasts, pairs = [], []
    gate = False
    for field in ("established", "across_positions"):
        event = np.array([s[field] is not None for s in summaries]).reshape(20, 3)
        times = np.array([s[field] or HORIZON for s in summaries]).reshape(20, 3)
        for l, r in ((0, 1), (0, 2), (1, 2)):
            lose, win = event[:, r], event[:, l]
            diff = win.astype(int)-lose.astype(int)
            a, b = int((diff == 1).sum()), int((diff == -1).sum())
            saving = times[:, r]-times[:, l]
            delta_gap = gap[:, l]-gap[:, r]
            test = field == "established" and l == 0 and (r == 1 or gate)
            p = exact_p(a, b) if test else None
            support = (p < .05 and a > b) if test else None
            if field == "established" and (l, r) == (0, 1):
                gate = support
            common = dict(endpoint=field, left=ARMS[l], right=ARMS[r])
            contrasts.append(dict(**common, left_only=a, right_only=b, both=int((win & lose).sum()),
                                  neither=int((~win & ~lose).sum()), **stats(diff, "difference"),
                                  exact_p=p, supported=support, **stats(saving, "saving"),
                                  **stats(delta_gap, "gap600")))
            for j, seed in enumerate(seeds):
                pairs.append(dict(**common, seed=seed, left_time=summaries[3*j+l][field],
                                  right_time=summaries[3*j+r][field], difference=diff[j],
                                  saving=saving[j], gap600=delta_gap[j]))
    return contrasts, pairs


def by_budget(runs):
    cells = []
    for i, arm in enumerate(ARMS):
        block = runs[i::3]
        for t in REPORT:
            counts = {f: sum((r[0][f] or HORIZON+1) <= t for r in block)
                      for f in ("discovery", "established", "across_positions")}
            correct, runner, miss = np.mean([r[1][t-1] for r in block], axis=0)
            exp, seen = np.mean([r[3][t-1] for r in block], axis=0)
            exp_r, seen_r = np.mean([r[4][t-1] for r in block], axis=0)
            cells.append(dict(condition=arm, budget=t, **counts,
                              capped_time=np.mean([min(r[0]["capped_time"], t) for r in block]),
                              expected_misses=exp, sampled_misses=seen, expected_runner=exp_r,
                              sampled_runner=seen_r, correct=correct, runner=runner, miss=miss,
                              kl=np.mean([r[2][t-1] for r in block])))
    return cells


def figure(runs, out, filename="onpolicy.png", omit_label="Omit runner-up KL"):
    x = np.arange(1, HORIZON+1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    colors = ("#007469", "#c15116", "#455c84")
    names = ("Full k3", omit_label, "No KL")
    for i, name in enumerate(names):
        block = runs[i::3]
        for ax, event in zip(axes[:2], ("established", "across_positions")):
            times = np.array([r[0][event] or HORIZON+1 for r in block])
            cumulative = (times[:, None] <= x).sum(0)
            ax.step(x, cumulative, where="post", color=colors[i], lw=2, label=name,
                    linestyle=("-", "-", "--")[i])
        mean = np.mean([r[1][:, 2] for r in block], axis=0)
        axes[2].plot(x, mean*100, color=colors[i], lw=1.8, linestyle=("-", "-", "--")[i])
    for i, (ax, title) in enumerate(zip(axes, ("Established", "Established across positions",
                                              "Mean rewarded-error probability"))):
        ax.set_title(title, fontsize=11, pad=10, weight="bold")
        ax.set(xlim=(0, HORIZON), xlabel="Training update")
        ax.set_xticks([0, 600, 1200, 1800, HORIZON])
        if i < 2:
            ax.set(ylim=(-.5, 20.5), yticks=[0, 5, 10, 15, 20])
        else:
            ax.set_ylim(-2, 102)
            ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.16)
    axes[0].set_ylabel("Runs out of 20")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(out/filename, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("replication", type=Path)
    args = parser.parse_args()
    runs = replay(args.archive, args.replication)
    out = args.archive.parent
    seeds = [r[0] for r in runs]
    contrasts, pairs = compare(seeds)
    for label, records in (("seeds", seeds), ("conditions", by_budget(runs)),
                           ("contrasts", contrasts), ("pairs", pairs)):
        write_csv(out/(label+".csv"), records)
    figure(runs, out)
    print("Verified", len(runs), "paths,", len(runs)*HORIZON*GROUP, "draws")
    print(contrasts[0])
