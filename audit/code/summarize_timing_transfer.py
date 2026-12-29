"""Validate paired paths, score the advance predictions and plot common-budget results."""
import csv
import gzip
from collections import defaultdict
from dataclasses import replace

import numpy as np

from timing_transfer import Arm, BUDGETS, N, RESULTS, SEEDS, arms

FIELDS = ("first_draw", "discovery", "established", "fork_confirmed", "missed_mass",
          "flagged_draws", "flagged_weight_sum", "flagged_advantage_sum", "missed_draws",
          "subsequent_missed_draws", "expected_missed_draws")
DTYPE = [(k, float if k in {"missed_mass", "flagged_weight_sum", "flagged_advantage_sum",
                            "expected_missed_draws"} else int) for k in FIELDS]


def read_paths():
    paths = defaultdict(lambda: defaultdict(list))
    seen = defaultdict(set)
    with gzip.open(RESULTS / "timing_transfer_paths.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            arm = Arm(row["task"], float(row["scale"]), float(row["overlap"]), float(row["penalty"]),
                      row["estimator"], float(row["kl"]), row["fork"])
            b = int(row["budget"])
            path = SEEDS.index(int(row["seed"])) * N + int(row["path"])
            assert 0 <= int(row["path"]) < N and b in BUDGETS and path not in seen[arm, b]
            seen[arm, b].add(path)
            paths[arm][b].append((path, tuple(row[k] or 0 for k in FIELDS)))
    assert set(paths) == set(arms())
    for arm, budgets in paths.items():
        previous = None
        assert set(budgets) == set(BUDGETS)
        for b in BUDGETS:
            assert seen[arm, b] == set(range(N * len(SEEDS)))
            arr = np.array([v for _, v in sorted(budgets[b])], dtype=DTYPE)
            budgets[b] = arr
            for event in ("discovery", "first_draw", "established", "fork_confirmed"):
                assert np.all((arr[event] >= 0) & (arr[event] <= b))
                if previous is not None:
                    old = previous[event] > 0
                    np.testing.assert_array_equal(previous[event][old], arr[event][old])
            assert np.all((arr["missed_mass"] >= 0) & (arr["missed_mass"] <= 1))
            assert np.all((arr["missed_draws"] == 0) == (arr["first_draw"] == 0))
            if arm.scale == 0:
                assert np.all(arr["flagged_draws"] == 0) and np.all(arr["flagged_weight_sum"] == 0)
            previous = arr
    base = Arm("four_prompt")
    for b in BUDGETS:
        for fork in ("full", "flagged_only", "omit_flagged", "switch_k2"):
            a = paths[replace(base, fork=fork)][b]
            np.testing.assert_array_equal(a["discovery"], paths[base][b]["discovery"])
            if fork == "full":
                np.testing.assert_array_equal(a, paths[base][b])
    return paths


def save(name, rows):
    with (RESULTS / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summaries(paths):
    rows = []
    for arm, budgets in paths.items():
        for b, arr in budgets.items():
            nflags = arr["flagged_draws"].sum()
            rows.append(dict(**vars(arm), budget=b, paths=len(arr),
                             discoveries=(arr["discovery"] > 0).sum(),
                             established=(arr["established"] > 0).sum(),
                             mean_time_capped_at_budget=np.where(arr["established"] > 0,
                                                                 arr["established"], b).mean(),
                             mean_missed_mass=arr["missed_mass"].mean(),
                             median_missed_mass=np.median(arr["missed_mass"]),
                             currently_at_least_10pct=(arr["missed_mass"] >= .1).sum(),
                             mean_flagged_draws=arr["flagged_draws"].mean(),
                             mean_flagged_net=arr["flagged_weight_sum"].sum()/nflags if nflags else "",
                             mean_flagged_advantage=arr["flagged_advantage_sum"].sum()/nflags if nflags else "",
                             mean_missed_draws=arr["missed_draws"].mean(),
                             mean_subsequent_missed_draws=arr["subsequent_missed_draws"].mean(),
                             mean_expected_missed_draws=arr["expected_missed_draws"].mean()))
    save("timing_transfer_by_budget.csv", rows)


def contrasts(paths):
    def event(arm):
        return (paths[arm][2400]["established"] > 0).astype(int)

    def difference(arm):
        return event(arm) - event(replace(arm, kl=.001))

    rows = []
    rng = np.random.default_rng(74103)
    resample = np.concatenate([i*N + rng.integers(N, size=(10000, N), dtype=np.int32)
                               for i in range(len(SEEDS))], axis=1)
    for task in ("original", "four_prompt"):
        base = Arm(task)
        high = difference(base)
        tests = {"D at baseline": high,
                 "D(baseline) minus D(removed)": high - difference(replace(base, scale=0))}
        if task == "four_prompt":
            tests.update({"D(k3) minus D(k2)": high - difference(replace(base, estimator="k2")),
                          "D(overlap 0) minus D(overlap .8)": high - difference(replace(base, overlap=.8)),
                          "fork full minus omit flagged": event(base) - event(replace(base, fork="omit_flagged"))})
        for name, delta in tests.items():
            ci = np.percentile(delta[resample].mean(axis=1) * 100, [2.5, 97.5])
            rows.append(dict(task=task, contrast=name, difference_pp=delta.mean()*100,
                             lower_pp=ci[0], upper_pp=ci[1],
                             stream1_pp=delta[:N].mean()*100, stream2_pp=delta[N:].mean()*100))
    save("timing_transfer_contrasts.csv", rows)
    for row in rows:
        print("{task} | {contrast} | {difference_pp:+.1f} [{lower_pp:+.1f}, {upper_pp:+.1f}]".format(**row))
    for fork in ("full", "flagged_only", "omit_flagged", "switch_k2"):
        arr = paths[replace(Arm("four_prompt"), fork=fork)][BUDGETS[-1]]
        d, c = arr["discovery"], arr["fork_confirmed"]
        eligible = (0 < d) & (d + 599 <= BUDGETS[-1])
        within = eligible & (0 < c) & (c <= d + 599)
        print(f"Fork {fork}, established within 600 updates of the event: {within.sum()}/{eligible.sum()}")


def plot(paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.3), sharex=True, sharey=True)
    styles = [(1., .001, "#a33646", "--"), (1., .1, "#a33646", "-"),
              (0., .001, "#146089", "--"), (0., .1, "#146089", "-")]
    for j, (task, title) in enumerate([("original", "Original task"), ("four_prompt", "Four-prompt task")]):
        axes[0, j].set_title(title, loc="left", weight="bold")
        for scale, kl, color, ls in styles:
            arr = paths[Arm(task, scale=scale, kl=kl)]
            label = ("Flagged present" if scale else "Flagged absent") + f", κ = {kl:g}"
            mass = [arr[b]["missed_mass"].mean() for b in BUDGETS]
            events = arr[BUDGETS[-1]]["established"]
            per_step = np.bincount(events[events > 0], minlength=BUDGETS[-1] + 1)
            cumulative = per_step.cumsum() * 100 / len(events)
            axes[0, j].step(np.arange(len(cumulative)), cumulative, where="post",
                            linestyle=ls, color=color, label=label)
            axes[1, j].plot(BUDGETS, np.array(mass)*100, ls, color=color, marker="o", ms=3)
        axes[1, j].set_xlabel("Updates from initialization")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(-3, 103)
        ax.set_xticks([0, 1200, 2400, 3600, 4800])
    axes[0, 0].set_ylabel("Paths established by budget (%)")
    axes[1, 0].set_ylabel("Mean missed mass at budget (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(RESULTS / "timing_transfer_budgets.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    data = read_paths()
    summaries(data)
    contrasts(data)
    plot(data)
