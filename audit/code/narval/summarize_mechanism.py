"""Audit the exposure, state-fork and estimator experiments against donor paths."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from mechanism import ARMS, FOLLOW, FORK, condition
from pilot import GROUP, REPLICATION_SEEDS, replication_condition, schedule
from summarize_pilot import HORIZON, REPORT, confirmed, load_run, write_csv
from summarize_replication import interval, paired_p
from summarize_sweep import read_json, verify_reference


@contextmanager
def seekable_archive(path):
    with tempfile.TemporaryFile() as temp:
        with gzip.open(path, "rb") as src:
            shutil.copyfileobj(src, temp)
        temp.seek(0)
        with tarfile.open(fileobj=temp, mode="r:") as archive:
            yield archive


def check_gradients(rows, ref, kappa, estimator):
    def values(name):
        return np.array([r[name] for r in rows])

    policy = values("train_probs")
    draws = values("natural")
    reward_draws = np.array([r.get("draws", r["natural"]) for r in rows])
    actions = np.arange(3)
    reward = np.array([0., -1.7, .3])[reward_draws]
    adv = (reward - reward.mean(1, keepdims=True))/(reward.std(1, ddof=1, keepdims=True)+1e-4)
    np.testing.assert_allclose(values("advantages"), adv, atol=3e-6)
    score = (reward_draws[:, :, None] == actions) - policy[:, None, :]
    np.testing.assert_allclose(values("reward_gradient"), (score*adv[:, :, None]).mean(1), atol=3e-6)
    log_ratio = np.log(ref[values("prompt")]/policy)
    if estimator == "categorical":
        kl_grad = kappa*policy*(log_ratio - (policy*log_ratio).sum(1, keepdims=True))
    else:
        selected = np.take_along_axis(log_ratio, draws, axis=1)
        weights = kappa * (selected if estimator == "k2" else np.expm1(selected))
        np.testing.assert_allclose(values("kl_weights"), weights, atol=2e-6, rtol=2e-5)
        kl_grad = (((draws[:, :, None] == actions) - policy[:, None, :])*weights[:, :, None]).mean(1)
    np.testing.assert_allclose(values("kl_gradient"), kl_grad, atol=3e-6, rtol=3e-5)


def fork_summary(archive, index, seed, ref, parent):
    branches = read_json(archive, index, "fork")
    prompts, uniforms = schedule(seed, HORIZON)
    summary = {"seed": seed, "start_gap": branches["start_gap"]}
    panel = np.frombuffer(archive.extractfile(f"results/{index}/panel.f32").read(),
                          dtype="<f4").reshape(HORIZON, 128, 3)[FORK-1].astype(float)
    np.testing.assert_allclose(np.log(panel[:, 2]/panel[:, 0]).mean(), summary["start_gap"], atol=2e-6)
    assert branches["0.0"][0]["train_probs"] == parent[FORK]["train_probs"]
    assert branches["0.0"][0]["natural"] == parent[FORK]["natural"]
    for field in ("train_probs", "natural", "advantages", "reward_gradient"):
        assert branches["0.0"][0][field] == branches["0.1"][0][field]
    for key, label in [("0.0", "zero"), ("0.1", "k3")]:
        rows = branches[key]
        assert len(rows) == FOLLOW
        assert [r["prompt"] for r in rows] == prompts[FORK:FORK+FOLLOW]
        assert [r["step"] for r in rows] == list(range(FORK+1, FORK+FOLLOW+1))
        probs = np.array([r["train_probs"] for r in rows])
        u = np.array(uniforms[FORK:FORK+FOLLOW])
        simulated = (u[:, :, None] >= probs.cumsum(1)[:, None, :2]).sum(2)
        np.testing.assert_array_equal(simulated, [r["natural"] for r in rows])
        check_gradients(rows, ref, float(key), "k3")
        miss = np.array([r["eval_probs"][2] for r in rows])
        summary[label+"_gap1"] = rows[0]["gap"]
        summary[label+"_gap120"] = rows[-1]["gap"]
        summary[label+"_expected"] = GROUP * probs[:, 2].sum()
        summary[label+"_realized"] = (simulated == 2).sum()
        summary[label+"_event"] = int(confirmed(miss >= .1) is not None)
        summary[label+"_end"] = miss[-1]
    for field in ("gap1", "gap120", "expected", "realized", "end"):
        summary["delta_"+field] = summary["k3_"+field] - summary["zero_"+field]
    # Exploratory diagnostics. Equality of draw counts alone can hide different slots.
    a, b = [np.array([r["natural"] for r in branches[k]]) for k in ("0.0", "0.1")]
    summary["different_miss_slots"] = np.count_nonzero((a == 2) != (b == 2))
    summary["different_draws"] = np.count_nonzero(a != b)
    summary["first_group_misses"] = np.count_nonzero(a[0] == 2)
    for field in ("reward_gradient", "kl_gradient"):
        for action, value in zip(("correct", "competitor", "miss"), branches["0.1"][0][field]):
            summary[field+"_"+action] = value
    return summary


def read_runs(original, intervention):
    runs = {name: [] for name in ("zero", "k3", *ARMS)}
    forks, schedules = [], []
    with seekable_archive(original) as control, seekable_archive(intervention) as experiment:
        reference = read_json(control, 0, "prompts")
        ref = np.array([row["initial_probabilities"] for row in reference])
        natural = [{k: v for k, v in r.items() if k != "initial_probabilities"} for r in reference]
        manifest = dict(line.split()[::-1] for line in
                        experiment.extractfile("manifest.sha256").read().decode().splitlines())
        raw_tapes = experiment.extractfile("tapes.json").read()
        assert hashlib.sha256(raw_tapes).hexdigest() == manifest["tapes.json"]
        tapes = json.loads(raw_tapes)
        for j, seed in enumerate(REPLICATION_SEEDS):
            donor = {}
            for name, idx in (("zero", 3*j), ("k3", 3*j+2)):
                run = load_run(control, idx, replication_condition)
                verify_reference(control, idx, natural, run[0], run[2])
                run[0]["arm"] = name
                runs[name].append(run)
                donor[name] = read_json(control, idx, "run")["history"]
            for a, arm in enumerate(ARMS):
                idx = 4*j+a
                assert read_json(experiment, idx, "prompts") == reference
                d = tapes.get(f"{seed}/{arm}", [])
                n = {"clamp": HORIZON, "early": FORK}.get(arm, 0)
                assert len(d) == n
                run = load_run(experiment, idx, condition, d)
                verify_reference(experiment, idx, natural, run[0], run[2])
                rows = read_json(experiment, idx, "run")["history"]
                check_gradients(rows, ref, run[0]["kappa"], arm)
                if n:
                    source = donor["zero" if arm == "clamp" else "k3"][:n]
                    assert d == [sum(r["train_probs"][:2]) for r in source]
                    reward = np.array([r["draws"] for r in rows[:n]])
                    actual = reward == 2
                    assigned = np.array([r["draws"] for r in source]) == 2
                    np.testing.assert_array_equal(actual, assigned)
                    # Same recipient scores and uniforms, before versus after forcing.
                    on_policy = np.array([r["natural"] for r in rows[:n]])
                    base = donor["k3" if arm == "clamp" else "zero"]
                    original_draws = np.array([r["draws"] for r in base[:n]])
                    first_change = np.flatnonzero((original_draws != reward).any(1))
                    prefix = int(first_change[0]) if first_change.size else n
                    if prefix:
                        np.testing.assert_allclose([r["eval_probs"] for r in rows[:prefix]],
                                                   [r["eval_probs"] for r in base[:prefix]], atol=2e-6)
                    schedules.append(dict(
                        seed=seed, arm=arm, duration=n, identical_prefix=prefix,
                        donor_vs_baseline_miss_changes=int((assigned != (original_draws == 2)).sum()),
                        natural_misses=int((on_policy == 2).sum()), reward_misses=int(actual.sum()),
                        added=int((actual & (on_policy != 2)).sum()),
                        removed=int((~actual & (on_policy == 2)).sum()),
                        other_swaps=int((~actual & (on_policy != 2) & (on_policy != reward)).sum())))
                if arm == "clamp":
                    forks.append(fork_summary(experiment, idx, seed, ref, rows))
                runs[arm].append(run)
    return runs, forks, schedules


def analyze(runs, forks, out):
    samples = np.random.default_rng(83000).integers(0, 20, size=(100000, 20))
    cells, contrasts, effects = [], [], []
    for name, block in runs.items():
        for t in REPORT:
            stats = [r[0] for r in block]
            correct, competitor, miss = np.mean([r[1][t-1] for r in block], axis=0)
            expected, realized = np.mean([r[4][t-1] for r in block], axis=0)
            cells.append(dict(arm=name, budget=t, established=sum((s["established"] or HORIZON+1) <= t for s in stats),
                              across_positions=sum((s["across_positions"] or HORIZON+1) <= t for s in stats),
                              capped_time=np.mean([min(t, s["capped_time"]) for s in stats]),
                              expected_policy_draws=expected, reward_draws=realized, correct=correct,
                              competitor=competitor, miss=miss, kl=np.mean([r[2][t-1] for r in block])))
    for left, right in [("k3", "clamp"), ("early", "zero"), ("clamp", "zero"),
                        ("k3", "k2"), ("k3", "categorical"), ("k2", "categorical")]:
        for field in ("established", "across_positions"):
            x, y = [[r[0][field] for r in runs[name]] for name in (left, right)]
            diff = np.array([int(a is not None)-int(b is not None) for a, b in zip(x, y)])
            saving = np.array([(b or HORIZON)-(a or HORIZON) for a, b in zip(x, y)])
            high = int((diff == 1).sum())
            low = int((diff == -1).sum())
            primary = (left, right, field) == ("k3", "clamp", "established")
            lower, upper = interval(diff, samples)
            lo, hi = interval(saving, samples)
            contrasts.append(dict(left=left, right=right, endpoint=field, left_only=high,
                                  right_only=low, difference=diff.mean(), lower=lower, upper=upper,
                                  p=paired_p(high, low) if primary else None,
                                  saving=saving.mean(), saving_low=lo, saving_high=hi))
    for key in forks[0]:
        if key.startswith(("delta_", "kl_gradient", "reward_gradient")):
            vals = np.array([r[key] for r in forks])
            lo, hi = interval(vals, samples)
            effects.append(dict(measure=key, mean=vals.mean(), lower=lo, upper=hi,
                                positive=int((vals > 0).sum()), negative=int((vals < 0).sum())))
    write_csv(out/"seeds.csv", [run[0] for block in runs.values() for run in block])
    for name, records in [("conditions", cells), ("contrasts", contrasts),
                          ("forks", forks), ("fork_effects", effects)]:
        write_csv(out/(name+".csv"), records)


def plot(runs, forks, out):
    palette = {"zero": "#526477", "k3": "#007d70", "early": "#aa4b07", "clamp": "#6950a1",
               "k2": "#2f61ad", "categorical": "#b14567"}
    labels = {"zero": "No KL", "k3": "Sampled k3", "clamp": "k3 + no-KL miss schedule",
              "early": "No KL + early k3 schedule", "k2": "Sampled k2", "categorical": "Exact categorical KL"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, names in zip(axes[:2], (("zero", "early", "clamp", "k3"), ("k2", "categorical", "k3"))):
        for name in names:
            steps = np.arange(1, HORIZON+1)
            events = [r[0]["established"] or HORIZON+1 for r in runs[name]]
            incidence = (np.array(events)[:, None] <= steps).sum(0)
            ax.step(steps, incidence, where="post", color=palette[name], lw=2,
                    label=f"{labels[name]} ({incidence[-1]}/20)")
        ax.set(xlim=(0, HORIZON), ylim=(-.4, 20.5), xlabel="Training update")
        ax.set_xticks([0, 600, 1200, 1800, 2400])
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    axes[0].set_ylabel("Runs established")
    axes[0].set_title("Exposure interventions")
    axes[1].set_title("KL estimators at κ = 0.1")
    ax = axes[2]
    for i, row in enumerate(sorted(forks, key=lambda r:r["delta_gap120"])):
        val = row["delta_gap120"]
        changed = bool(row["different_miss_slots"])
        ax.barh(i, val, color=palette["early"] if changed else palette["k3"])
    ax.axvline(0, lw=.8, color="black")
    ax.set(yticks=[], xlabel="Difference in miss − correct logit gap (k3 − no KL)",
           title="Matched states after 120 updates")
    ax.legend(handles=[Patch(color=palette["k3"], label="Same miss slots"),
                       Patch(color=palette["early"], label="Different miss slots")],
              loc="lower right", fontsize=8, frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(out/"mechanism.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("replication", type=Path)
    parser.add_argument("mechanism", type=Path)
    args = parser.parse_args()
    runs, forks, schedules = read_runs(args.replication, args.mechanism)
    write_csv(args.mechanism.parent/"schedules.csv", schedules)
    analyze(runs, forks, args.mechanism.parent)
    plot(runs, forks, args.mechanism.parent)
    print("Verified", sum(map(len, runs.values())), "paths and", 2*len(forks), "short branches")
