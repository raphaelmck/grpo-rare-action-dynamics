"""Reconstruct the paired probability sweep from the pilot and sweep archives."""
import argparse
import itertools
import json
import tarfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pilot import condition, schedule, SEEDS, SWEEP, sweep_condition
from summarize_pilot import HORIZON, REPORT, load_run, write_csv


def read_json(archive, i, filename):
    return json.load(archive.extractfile(f"results/{i}/{filename}.json"))


def verify_reference(archive, index, raw_rows, summary, panel_kl):
    prompt_rows = read_json(archive, index, "prompts")
    raw = [{k: v for k, v in row.items() if k != "initial_probabilities"} for row in prompt_rows]
    assert raw == raw_rows
    p = np.array([row["raw_probabilities"] for row in raw])
    q = np.array([row.get("initial_probabilities", row["raw_probabilities"]) for row in prompt_rows])
    a, b, c = p.T
    factor = summary.get("odds_multiplier", 1.)
    new_miss = (a+c) * (factor*c) / (a+factor*c)
    expected = np.column_stack([a+c-new_miss, b, new_miss])
    np.testing.assert_allclose(q, expected, atol=2e-6)
    train, evaluation = q[:256], q[256:]
    if "target" in summary:
        assert abs(train[:, 2].mean() - summary["target"]) < 1e-5
    # Independently recover sampled weights and evaluation KL from probabilities.
    history = read_json(archive, index, "run")["history"]
    prompts, _ = schedule(summary["seed"], HORIZON)
    policy = np.array([row["train_probs"] for row in history])
    draws = np.array([row.get("natural", row["draws"]) for row in history])
    np.testing.assert_allclose(policy[0], train[prompts[0]], atol=1e-6)
    ratio = np.take_along_axis(train[prompts] / policy, draws, axis=1)
    recorded = np.array([row["kl_weights"] for row in history])
    if summary.get("arm") == "categorical":
        assert (recorded == 0).all()
    else:
        weight = np.log(ratio) if summary.get("arm") == "k2" else ratio-1.
        np.testing.assert_allclose(recorded, summary["kappa"]*weight, rtol=1e-5, atol=1e-6)
    binary = archive.extractfile(f"results/{index}/panel.f32").read()
    panel = np.frombuffer(binary, dtype="<f4").reshape(HORIZON, 128, 3).astype(float)
    log_ratio = np.log(np.maximum(panel, 1e-300) / evaluation)
    np.testing.assert_allclose((panel*log_ratio).sum(2).mean(1), panel_kl, atol=2e-6, rtol=1e-5)
    summary.update(train_start=train[:, 2].mean(), eval_start=evaluation[:, 2].mean(),
                   competitor_start=evaluation[:, 1].mean(), initial_above_10=int((evaluation[:, 2] >= .1).sum()))


def read_runs(pilot_file, sweep_file):
    groups = []
    with tarfile.open(pilot_file) as pilot, tarfile.open(sweep_file) as sweep:
        raw_rows = read_json(pilot, 0, "prompts")
        for level in range(len(SWEEP) + 1):
            block = []
            for seed in range(len(SEEDS)):
                pair = []
                for arm in range(2):
                    if level == 0:
                        archive, configure, index = pilot, condition, seed*6 + arm*2
                    else:
                        archive, configure = sweep, sweep_condition
                        index = seed*6 + (level-1)*2 + arm
                    run = load_run(archive, index, configure)
                    summary, _, kl, _, _ = run
                    verify_reference(archive, index, raw_rows, summary, kl)
                    summary.update(level=level, target=summary.get("target"),
                                   odds_multiplier=summary.get("odds_multiplier", 1.))
                    pair.append(run)
                block.append(pair)
            starts = [run[0]["eval_start"] for pair in block for run in pair]
            assert np.ptp(starts) < 1e-7
            groups.append(block)
    return groups


def tabulate(groups, out):
    seeds, cells, comparisons = [], [], []
    resamples = np.array(list(itertools.product(range(4), repeat=4)))
    for level, block in enumerate(groups):
        first = block[0][0][0]
        info = dict(level=level, train_start=first["train_start"], eval_start=first["eval_start"])
        for arm in range(2):
            runs = [pair[arm] for pair in block]
            summaries = [r[0] for r in runs]
            seeds.extend(summaries)
            for t in REPORT:
                expected, sampled = np.mean([run[4][t-1] for run in runs], axis=0)
                correct, competitor, miss = np.mean([run[1][t-1] for run in runs], axis=0)

                def count(field):
                    return sum((s[field] or HORIZON+1) <= t for s in summaries)

                cells.append(dict(**info, kappa=summaries[0]["kappa"], budget=t,
                                  discovered=count("discovery"), established=count("established"),
                                  across_positions=count("across_positions"),
                                  capped_time=np.mean([min(s["capped_time"], t) for s in summaries]),
                                  expected_misses=expected, sampled_misses=sampled,
                                  correct=correct, competitor=competitor, miss=miss,
                                  kl=np.mean([run[2][t-1] for run in runs])))
        for field in ("established", "across_positions"):
            times = np.array([[run[0][field] or HORIZON for run in pair] for pair in block])
            delta = times[:, 0] - times[:, 1]
            lower, upper = np.quantile(delta[resamples].mean(1), [.025, .975])
            events = sum(run[0][field] is not None for pair in block for run in pair)
            comparisons.append(dict(**info, event=field, events=events, mixed=0 < events < 8,
                                    saving=delta.mean(), lower=lower, upper=upper,
                                    **dict(zip(map(str, SEEDS), delta))))
    write_csv(out / "seeds.csv", seeds)
    write_csv(out / "conditions.csv", cells)
    write_csv(out / "contrasts.csv", comparisons)


def plot(groups, out):
    fig, axes = plt.subplots(2, len(groups), figsize=(14, 6.6), sharex=True, sharey="row")
    x = np.arange(1, HORIZON+1)
    for col, block in enumerate(groups):
        initial = block[0][0][0]["eval_start"]
        axes[0, col].set_title(f"{100*initial:.3f}% initially", weight="bold")
        for arm, color in enumerate(("#274c77", "#b34c08")):
            paths = [pair[arm] for pair in block]
            label = f"κ = {paths[0][0]['kappa']:g}"
            for row in range(2):
                ax = axes[row, col]
                values = np.array([r[1][:, 2] if row == 0 else r[3] for r in paths])*100
                ax.plot(x, values.T, lw=.7, color=color, alpha=.4)
                ax.plot(x, values.mean(0), lw=1.8, color=color, label=label)
                ax.set_xticks([0, 800, 1600, 2400])
                ax.set_xlim(0, HORIZON)
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(alpha=.15)
        axes[0, col].axhline(10, color=".4", linestyle="--", lw=.9)
        axes[0, col].set_yscale("log")
        axes[1, col].set_xlabel("Update")
        axes[1, col].set_ylim(30, 102)
    axes[0, 0].set_ylabel("Miss probability (%) · log scale")
    axes[1, 0].set_ylabel("Most common letter (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.text(.5, .015, "Initial probabilities use the evaluation panel. Thin lines show seeds, bold lines show means. Dashed lines mark 10%.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .92))
    fig.savefig(out / "trajectories.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path)
    parser.add_argument("sweep", type=Path)
    args = parser.parse_args()
    groups = read_runs(args.pilot, args.sweep)
    tabulate(groups, args.sweep.parent)
    plot(groups, args.sweep.parent)
