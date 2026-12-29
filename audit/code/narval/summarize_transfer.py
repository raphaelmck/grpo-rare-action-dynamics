"""Verify the copying task and analyze the prespecified seed-matched contrasts."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

import copy_task
from summarize_onpolicy import ARMS, by_budget, compare, replay_frozen
from summarize_pilot import GROUP, HORIZON, write_csv

SCREEN_SHA = "5af4d309d8bf7f52c25c7664922cb4664fa55e3617288c22d004b0cc82caca39"


def check_task(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SCREEN_SHA
    with path.open() as src:
        for known, line in zip(copy_task.examples(), src, strict=True):
            row = json.loads(line)
            assert all(row[k] == v for k, v in known.items())
            assert row["content"] in row["prompt"]
            t, options = row["target"], row["choices"]
            answers = [options[i] for i in row["role_to_letter"]]
            assert t == answers[0] and len(answers[1]) == len(t) and len(answers[2]) == len(t)+2
            assert sum(a != b for a, b in zip(t, answers[1])) == 1
            assert [copy_task.grade(t, a) for a in answers] == [0., -1.7, .3]
    selected = copy_task.select(path, copy_task.TEMPERATURE)
    extra = copy_task.generalization(path, selected)
    assert len({r["target"] for r in selected+extra}) == 768
    assert len({r["prompt"] for r in selected+extra}) == 768
    return selected, extra


def read_panels(archive, screen):
    selected, extra = check_task(screen)
    targets = [r["target"] for r in extra]
    pos = np.array([r["role_to_letter"][2] for r in extra])
    assert np.bincount(pos).tolist() == [128]*3
    panels = []
    with tarfile.open(archive, mode="r|gz") as src:
        for member in src:
            if member.name == "manifest.sha256":
                manifest = dict(line.split()[::-1] for line in src.extractfile(member).read().decode().splitlines())
                assert manifest["copy.jsonl"] == SCREEN_SHA
            if member.name == "results/0/prompts.json":
                frozen = json.load(src.extractfile(member))
                for r, s in zip(frozen, selected, strict=True):
                    assert {k: r[k] for k in s} == s
                    assert r["raw_probabilities"] == r["initial_probabilities"]
                ref = np.asarray([r["initial_probabilities"] for r in frozen])
                assert (ref > 0).all() and np.isfinite(ref).all()
                np.testing.assert_allclose(ref.sum(1), 1., atol=1e-6)
            if not member.name.endswith("/generalization.json"):
                continue
            i = int(member.name.split("/")[1])
            assert i == len(panels)
            row = json.load(src.extractfile(member))
            assert row["targets"] == targets
            if i == 0:
                initial = row["start"]
            assert initial == row["start"]
            stats = dict(seed=copy_task.SEEDS[i//3], condition=ARMS[i%3])
            for key in ("start", "end"):
                p = np.asarray(row[key])
                assert p.shape == (384, 3) and (p >= 0.).all() and np.isfinite(p).all()
                np.testing.assert_allclose(p.sum(1), 1., atol=1.e-6)
                for j, role in enumerate(("correct", "competitor", "miss")):
                    stats[key+"_"+role] = p[:, j].mean()
                for j, letter in enumerate("ABC"):
                    stats[key+"_miss_"+letter] = p[pos == j, 2].mean()
            panels.append(stats)
    assert len(panels) == 60
    return frozen, panels, ref


def generalization(panels):
    fields = list(panels[0])[2:]
    summary = [dict(condition=arm, **{k: np.mean([r[k] for r in panels[j::3]]) for k in fields})
               for j, arm in enumerate(ARMS)]
    samples = np.random.default_rng(104000).integers(0, 20, size=(100000, 20))
    end = np.array([r["end_miss"] for r in panels]).reshape(20, 3)
    contrasts = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = end[:, i]-end[:, j]
        lo, hi = np.quantile(d[samples].mean(1), [.025, .975])
        contrasts.append(dict(left=ARMS[i], right=ARMS[j], mean=d.mean(), lower=lo, upper=hi,
                              positive=int((d > 0).sum()), negative=int((d < 0).sum())))
    return summary, contrasts


def plot(runs, panels, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.7))
    colors = ("#007469", "#b64e13", "#475b86")
    labels = ("Full k3", "Omit substitution KL", "No KL")
    x = np.arange(1, HORIZON+1)
    for j, label in enumerate(labels):
        block = runs[j::3]
        times = np.array([r[0]["established"] or HORIZON+1 for r in block])
        axes[0].step(x, (times[:, None] <= x).sum(0), where="post", lw=2.2, color=colors[j],
                     linestyle=("-", "-", "--")[j], label=label)
    ax = axes[0]
    ax.set(xlim=(0, HORIZON), ylim=(-.10, 3.1), yticks=[0, 1, 2, 3],
           xticks=[0,600,1200,1800,2400], ylabel="Runs out of 20", xlabel="Training update",
           title="Established by update")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    panel_y = [np.array([r[0]["final_miss"] for r in runs]).reshape(20, 3),
               np.array([r["end_miss"] for r in panels]).reshape(20, 3)]
    for ax, vals, title in zip(axes[1:], panel_y, ("128 screened targets", "384 additional targets")):
        pct = 100*vals
        for y in pct:
            ax.plot([0, 1], y[[1, 0]], color="#84959d", alpha=.65, lw=1.1, zorder=1)
        for i, j in enumerate((1, 0)):
            ax.scatter(np.full(20, i), pct[:, j], color=colors[j], s=25, edgecolor="white", lw=.45, zorder=2)
        ax.set_yscale("log")
        ax.set(xlim=(-.24,1.24), ylim=(.001,160), title=title, ylabel="Final miss probability (log scale)")
        ax.set_xticks([0,1], ["Omit substitution KL", "Full k3"])
        ax.set_yticks([.001,.01,.1,1,10,100])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}%"))
        assert pct[:, :2].min() >= .001
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=.17)
    fig.tight_layout(w_pad=2)
    fig.savefig(out/"transfer.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    out = args.archive.parent
    frozen, extra, ref = read_panels(args.archive, out/"copy.jsonl")
    results = replay_frozen(args.archive, frozen, copy_task.condition, copy_task.SEEDS)
    summaries = [run[0] for run in results]
    contrasts, pairs = compare(summaries, copy_task.SEEDS, 104000)
    general, diffs = generalization(extra)
    init = [dict(panel=label, correct=p[:, 0].mean(), competitor=p[:, 1].mean(), miss=p[:, 2].mean())
            for label, p in (("train", ref[:256]), ("evaluation", ref[256:]))]
    for name, rows in (("initial", init), ("seeds", summaries), ("conditions", by_budget(results)),
                       ("contrasts", contrasts), ("pairs", pairs), ("extra_seeds", extra),
                       ("extra", general), ("extra_differences", diffs)):
        write_csv(out/(name+".csv"), rows)
    plot(results, extra, out)
    print("Verified", len(results), "paths,", len(results)*HORIZON*GROUP, "draws")
    print(contrasts[0])


if __name__ == "__main__":
    main()
