"""Audit all matched draws, summarize timing, and plot the Narval pilot."""
import argparse
import csv
import hashlib
import itertools
import json
import tarfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pilot import GROUP, KAPPAS, SEEDS, condition, schedule


HORIZON = 2400
REPORT = (120, 600, 1200, 2400)


def first(event):
    found = np.flatnonzero(event)
    return int(found[0]) + 1 if found.size else None


def confirmed(above):
    counts = np.convolve(above.astype(int), np.ones(20, dtype=int))[:HORIZON]
    return first(counts == 20)


def load_run(archive, index, configure=condition, cutoffs=()):
    run = json.load(archive.extractfile(f"results/{index}/run.json"))
    cfg = configure(index)
    assert run["config"] == cfg
    rows = run["history"]
    assert len(rows) == HORIZON
    prompts, uniforms = schedule(cfg["seed"], HORIZON)
    assert [r["prompt"] for r in rows] == prompts
    assert [r["step"] for r in rows] == list(range(1, HORIZON+1))

    def array(key):
        return np.asarray([r[key] for r in rows])

    probs = array("train_probs")
    evaluation = array("eval_probs")
    kl = array("kl")
    assert np.isfinite(kl).all() and kl.min() >= -1e-5
    for values in (probs, evaluation):
        assert (values >= 0).all()
        np.testing.assert_allclose(values.sum(1), 1., atol=1e-6)
    draws = array("draws")
    boundaries = probs.cumsum(1)[:, None, :2]
    replay = (np.asarray(uniforms)[:, :, None] >= boundaries).sum(2)
    if "arm" in cfg:
        np.testing.assert_array_equal(array("natural"), replay)
    if len(cutoffs):
        d = np.asarray(cutoffs)[:, None]
        u = np.asarray(uniforms)[:len(d)]
        correct = probs[:len(d), :1] / probs[:len(d), :2].sum(1, keepdims=True)
        replay[:len(d)] = np.where(u >= d, 2, (u / d >= correct).astype(int))
    np.testing.assert_array_equal(draws, replay)
    reward = np.array([0., cfg["competitor"], .3])[draws]
    expected = (reward - reward.mean(1, keepdims=True)) / (reward.std(1, ddof=1, keepdims=True)+1e-4)
    advantage = array("advantages")
    np.testing.assert_allclose(advantage, expected, atol=3e-6)
    if cfg["kappa"] == 0:
        assert (array("kl_weights") == 0).all()
    discovery = first(((draws == 2) & (advantage > 0)).any(1))
    if cfg["competitor"] == 0:
        assert np.abs(kl[:discovery-1 if discovery else HORIZON]).max(initial=0) < 1e-6

    miss = evaluation[:, 2]
    event = confirmed(miss >= .1)
    # Exploratory check. A constant letter can pass the missed-mass threshold.
    prompts = json.load(archive.extractfile(f"results/{index}/prompts.json"))[-128:]
    roles = np.array([p["role_to_letter"] for p in prompts])
    data = archive.extractfile(f"results/{index}/panel.f32").read()
    panel = np.frombuffer(data, dtype="<f4").reshape(HORIZON, 128, 3)
    np.testing.assert_allclose(panel.mean(1), evaluation, atol=2e-6)
    by_letter = np.take_along_axis(panel, roles.argsort(1)[None], axis=2).mean(1, dtype=float)
    max_letter = by_letter.max(1)
    # Can the model pick the smallest number in every answer position?
    conditional = np.stack([panel[:, roles[:, 2] == letter, 2].mean(1) for letter in range(3)])
    weakest = conditional.min(0)
    across_positions = confirmed(weakest >= .5)
    if event:
        window = by_letter[event-20:event].mean(0)
        dominant = "ABC"[window.argmax()]
        concentration = window.max()
    else:
        dominant = concentration = None
    summary = dict(**cfg, job=run["job"], first_draw=first((draws == 2).any(1)),
                   discovery=discovery, established=event, capped_time=event or HORIZON,
                   expected_misses=GROUP*probs[:, 2].sum(), sampled_misses=int((draws == 2).sum()),
                   sampled_competitors=int((draws == 1).sum()), peak_miss=miss.max(),
                   final_miss=miss[-1], final_correct=evaluation[-1, 0], final_kl=kl[-1],
                   event_letter=dominant, event_letter_share=concentration,
                   first_95pct_letter=first(max_letter >= .95), final_letter_share=max_letter[-1],
                   final_letter="ABC"[by_letter[-1].argmax()], across_positions=across_positions,
                   final_weakest_position=weakest[-1])
    exposure = np.cumsum(np.column_stack([GROUP * probs[:, 2], (draws == 2).sum(1)]), axis=0)
    return summary, evaluation, kl, max_letter, exposure


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def contrasts(summaries):
    time = np.array([s["capped_time"] for s in summaries]).reshape(len(SEEDS), 6)
    penalized = time[:, 0] - time[:, 2]
    neutral = time[:, 3] - time[:, 5]
    resamples = np.array(list(itertools.product(range(len(SEEDS)), repeat=len(SEEDS))))
    results = []
    for name, values in [("penalized", penalized), ("neutral", neutral),
                         ("interaction", penalized-neutral)]:
        lower, upper = np.quantile(values[resamples].mean(1), [.025, .975])
        results.append(dict(contrast=name, mean=values.mean(), bootstrap_low=lower,
                            bootstrap_high=upper, **dict(zip(map(str, SEEDS), values))))
    return results


def plot(panel, letter_share, out):
    colors = ["#274c77", "#b34c08", "#007766"]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, sharey="row")
    steps = np.arange(1, HORIZON+1)
    for col, title in enumerate(["Penalized competitor", "Neutral competitor"]):
        axes[0, col].set_title(title, fontweight="bold")
        for row, variable in enumerate([panel[:, :, 2], panel[:, :, 0], letter_share]):
            ax = axes[row, col]
            for j, kappa in enumerate(KAPPAS):
                lines = variable[col*3+j::6] * 100
                ax.plot(steps, lines.T, lw=.6, color=colors[j], alpha=.35)
                ax.plot(steps, lines.mean(0), lw=1.6, color=colors[j], label=f"κ = {kappa:g}")
            ax.set_xlim(0, HORIZON)
            ax.set_xticks([0, 600, 1200, 1800, 2400])
            ax.grid(alpha=.15)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, col].set_yscale("log")
        axes[2, col].set_xlabel("Training update")
    axes[0, 0].set_ylabel("Missed answer (%) · log scale")
    axes[1, 0].set_ylabel("Correct answer (%)")
    axes[2, 0].set_ylabel("Most common letter (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.text(.5, .012, "Thin lines show individual seeds. Thick lines show means across four seeds.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .045, 1, .93))
    fig.savefig(out / "trajectories.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    out = args.archive.parent
    with tarfile.open(args.archive) as archive:
        prompt_hashes = {hashlib.sha256(archive.extractfile(f"results/{i}/prompts.json").read()).hexdigest()
                         for i in range(24)}
        print("Distinct reference files", len(prompt_hashes))
        runs = [load_run(archive, i) for i in range(24)]
    summaries = [run[0] for run in runs]
    panel = np.stack([run[1] for run in runs])
    kl = np.stack([run[2] for run in runs])
    exposure = np.stack([run[4] for run in runs])
    for i in range(3, 24, 6):
        assert len({s["discovery"] for s in summaries[i:i+3]}) == 1
    cells = []
    for arm in range(6):
        block = summaries[arm::6]
        for t in REPORT:
            expected, sampled = exposure[arm::6, t-1].mean(0)
            cells.append(dict(competitor=block[0]["competitor"], kappa=block[0]["kappa"], budget=t,
                              discovered=sum(bool(s["discovery"] and s["discovery"] <= t) for s in block),
                              established=sum(bool(s["established"] and s["established"] <= t) for s in block),
                              capped_time=np.mean([min(t, s["capped_time"]) for s in block]),
                              expected_misses=expected, sampled_misses=sampled,
                              correct=panel[arm::6, t-1, 0].mean(), miss=panel[arm::6, t-1, 2].mean(),
                              kl=kl[arm::6, t-1].mean()))
    write_csv(out / "seeds.csv", summaries)
    write_csv(out / "conditions.csv", cells)
    write_csv(out / "contrasts.csv", contrasts(summaries))
    plot(panel, np.stack([run[3] for run in runs]), out)
    for row in cells:
        if row["budget"] == HORIZON:
            print(row)
    print(contrasts(summaries))


if __name__ == "__main__":
    main()
