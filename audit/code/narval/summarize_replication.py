"""Replay the 60 fresh-seed trajectories and score the frozen Narval replication."""
import argparse
import math
import tarfile

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pilot import KAPPAS, REPLICATION_SEEDS, replication_condition
from summarize_pilot import HORIZON, REPORT, load_run, write_csv
from summarize_sweep import read_json, verify_reference


def paired_p(wins, losses):
    discordant = wins + losses
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
    return min(1., 2 * tail / 2**discordant)


def replay(archive_path, baseline):
    with tarfile.open(baseline) as source:
        frozen = read_json(source, 0, "prompts")
    rows = []
    with tarfile.open(archive_path) as archive:
        for index in range(len(REPLICATION_SEEDS)*len(KAPPAS)):
            run = load_run(archive, index, replication_condition)
            summary, _, kl, _, _ = run
            verify_reference(archive, index, frozen, summary, kl)
            rows.append(run)
    assert np.ptp([row[0]["eval_start"] for row in rows]) < 1e-7
    return rows


def interval(values, resamples):
    return np.quantile(values[resamples].mean(axis=1), [.025, .975])


def compare(summaries):
    resamples = np.random.default_rng(82000).integers(0, 20, size=(100000, 20))
    contrasts, pairs = [], []
    primary = False
    for field in ("established", "across_positions"):
        event = np.array([r[field] is not None for r in summaries]).reshape(20, 3)
        times = np.array([r[field] or HORIZON for r in summaries]).reshape(20, 3)
        for j, lower_k in enumerate(KAPPAS[:2]):
            delta = event[:, 2].astype(int) - event[:, j].astype(int)
            savings = times[:, j] - times[:, 2]
            wins = int((delta == 1).sum())
            losses = int((delta == -1).sum())
            difference_ci = interval(delta, resamples)
            savings_ci = interval(savings, resamples)
            p = paired_p(wins, losses)
            tested = field == "established" and (j == 0 or primary)
            supported = tested and p < .05 and wins > losses
            if field == "established" and j == 0:
                primary = supported
            contrasts.append(dict(endpoint=field, lower=lower_k, higher=.1,
                                  higher_only=wins, lower_only=losses,
                                  both=int((event[:, j] & event[:, 2]).sum()),
                                  neither=int((~event[:, j] & ~event[:, 2]).sum()),
                                  incidence_difference=delta.mean(), ci_low=difference_ci[0],
                                  ci_high=difference_ci[1], exact_p=p if tested else None,
                                  supported=supported if tested else None,
                                  mean_saving=savings.mean(), saving_low=savings_ci[0],
                                  saving_high=savings_ci[1]))
            for seed, d, s in zip(REPLICATION_SEEDS, delta, savings):
                pairs.append(dict(seed=seed, endpoint=field, lower=lower_k, higher=.1,
                                  incidence_difference=d, saving=s))
    return contrasts, pairs


def by_budget(runs):
    cells = []
    for j, kappa in enumerate(KAPPAS):
        block = runs[j::3]
        summaries = [run[0] for run in block]
        for t in REPORT:
            counts = {field: sum((row[field] or HORIZON+1) <= t for row in summaries)
                      for field in ("discovery", "established", "across_positions")}
            correct, competitor, miss = np.mean([run[1][t-1] for run in block], axis=0)
            expected, sampled = np.mean([run[4][t-1] for run in block], axis=0)
            cells.append(dict(kappa=kappa, budget=t, **counts,
                              capped_time=np.mean([min(row["capped_time"], t) for row in summaries]),
                              expected_misses=expected, sampled_misses=sampled,
                              correct=correct, competitor=competitor, miss=miss,
                              kl=np.mean([run[2][t-1] for run in block])))
    return cells


def plot(runs, path):
    colors = ["#244874", "#bd5704", "#008372"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    x = np.arange(1, HORIZON+1)
    for j, kappa in enumerate(KAPPAS):
        block = runs[j::3]
        for ax, event in zip(axes, ("established", "across_positions")):
            times = [run[0][event] or HORIZON+1 for run in block]
            cumulative = (np.array(times)[:, None] <= x).mean(0)
            ax.step(x, cumulative*100, where="post", color=colors[j], lw=2.1, label=f"κ = {kappa:g}")
        current = np.array([run[1][:, 2] for run in block])
        axes[2].plot(x, current.mean(0)*100, color=colors[j], lw=1.8)
    for ax, title in zip(axes, ["Established by update", "Established across positions", "Current mean miss probability"]):
        ax.set_title(title, fontsize=11, weight="bold", pad=10)
        ax.set(xlim=(0, HORIZON), ylim=(-2, 102), xlabel="Training update")
        ax.set_xticks([0, 600, 1200, 1800, HORIZON])
        ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
    fig.text(.5, .025, "20 matched seeds per condition. Both establishment criteria require 20 consecutive updates.", ha="center")
    fig.tight_layout(rect=(0, .07, 1, .9))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    runs = replay(args.archive, args.pilot)
    out = args.archive.parent
    summaries = [run[0] for run in runs]
    contrasts, pairs = compare(summaries)
    cells = by_budget(runs)
    write_csv(out / "seeds.csv", summaries)
    write_csv(out / "conditions.csv", cells)
    write_csv(out / "contrasts.csv", contrasts)
    write_csv(out / "pairs.csv", pairs)
    plot(runs, out / "replication.png")
    print("Verified", len(runs), "runs, evaluation start", summaries[0]["eval_start"])
    for row in contrasts:
        print(row)


if __name__ == "__main__":
    main()
