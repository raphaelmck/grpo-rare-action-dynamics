"""Reproduce the reference-mass transfer and check both copy-task panels."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

import copy_anchor
import summarize_anchor as study
from summarize_pilot import write_csv
from summarize_transfer import check_task, SCREEN_SHA

BASELINE = "0a0de41dfea1daeee623c6b0b1534339ce3a830a85ee51feb00590f341c78270"
CODE = "4bc5e9bd9efa291c7f1295072f243011e4e6fdf4b4687f4d5a4e96c6b86a2c2b"
BOOTSTRAP = 126000
ARMS = "ABCD"


def baseline_data(path):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == BASELINE
    selected, extra = check_task(path.with_name("copy.jsonl"))
    with tarfile.open(path, "r|gz") as src:
        for member in src:
            if member.name == "results/0/prompts.json":
                frozen = json.load(src.extractfile(member))
                for r, s in zip(frozen, selected, strict=True):
                    assert {k:r[k] for k in s} == s
                    assert r["raw_probabilities"] == r["initial_probabilities"]
            if member.name == "results/0/generalization.json":
                original = json.load(src.extractfile(member))
                break
    assert original["targets"] == [r["target"] for r in extra]
    pos = np.array([r["role_to_letter"][2] for r in extra])
    np.testing.assert_array_equal(np.bincount(pos), [128]*3)
    return original, pos


def endpoint(row, original, pos):
    assert row["targets"] == original["targets"] and row["start"] == original["start"]
    stats = {}
    for key in ("start", "end"):
        p = np.asarray(row[key])
        assert p.shape == (384, 3) and (p >= 0.).all() and np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1), 1., atol=1.e-6)
        for j, name in enumerate(("correct", "competitor", "miss")):
            stats[key+"_"+name] = p[:, j].mean()
        for j, letter in enumerate("ABC"):
            stats[key+"_miss_"+letter] = p[pos == j, 2].mean()
    return stats


def panels(path, baseline, seeds):
    original, pos = baseline_data(baseline)
    code = path.with_name("code.sha256").read_bytes()
    assert hashlib.sha256(code).hexdigest() == CODE
    expected = dict(line.split()[::-1] for line in code.decode().splitlines())
    rows = []
    with tarfile.open(path, "r|gz") as src:
        for m in src:
            if m.name == "manifest.sha256":
                manifest = dict(line.split()[::-1] for line in src.extractfile(m).read().decode().splitlines())
                assert manifest["copy.jsonl"] == SCREEN_SHA
                assert expected.items() <= manifest.items()
            if not m.name.endswith("/generalization.json"):
                continue
            i = len(rows)
            assert m.name == f"results/{i}/generalization.json"
            s = seeds[i]
            assert s["temperature"] == 3. and s["seed"] == 126001+10*(i//4)
            row = json.load(src.extractfile(m))
            rows.append(dict(seed=s["seed"], anchor=s["anchor"], **endpoint(row, original, pos)))
    assert len(rows) == len(seeds) == 80
    return rows


def panel_stats(seeds, extra):
    assert [(r["seed"], r["anchor"]) for r in seeds] == [(r["seed"], r["anchor"]) for r in extra]
    idx = np.random.default_rng(BOOTSTRAP).integers(0,20,size=(100000,20))
    diffs, summaries = [], []
    for panel, rows, field in (("screened",seeds,"final_miss"),("additional",extra,"end_miss")):
        v = np.array([r[field] for r in rows]).reshape(20,4)
        for j, arm in enumerate(ARMS):
            summaries.append(dict(panel=panel, anchor=arm, mean=v[:,j].mean(), median=np.median(v[:,j])))
        for i in range(4):
            for j in range(i+1,4):
                d = v[:,i]-v[:,j]
                medlo, medhi = np.quantile(np.median(d[idx],axis=1), [.025,.975])
                diffs.append(dict(panel=panel, contrast=ARMS[i]+"-"+ARMS[j],
                                  **study.describe(d,idx), median=np.median(d),
                                  median_lower=medlo, median_upper=medhi))
    return summaries, diffs

def sensitivity(seeds, extra):
    """Post hoc influence check. Positive T means a delay under B."""
    rows = []
    values = {}
    for name, source, field in (("E_A_B", seeds, "E"), ("T_B_A", seeds, "T"),
                                ("screened_A_B", seeds, "final_miss"),
                                ("additional_A_B", extra, "end_miss")):
        v = np.array([r[field] for r in source]).reshape(20,4)
        values[name] = v[:,1]-v[:,0] if field == "T" else v[:,0]-v[:,1]
    for j, seed in enumerate(copy_anchor.SEEDS):
        rows.append(dict(omitted_seed=seed, **{k:np.delete(v,j).mean() for k,v in values.items()}))
    return rows


def plot(seeds, extra, out):
    fig, axes = plt.subplots(1, 4, figsize=(15,4.65), gridspec_kw=dict(width_ratios=[1.3,1,1,1]))
    ax = axes[0]
    x = np.arange(1,2401)
    peak = 0
    for j, label in enumerate(study.LABELS):
        events = np.array([r["established"] or 2401 for r in seeds[j::4]])
        counts = (events[:,None]<=x).sum(0)
        peak = max(peak, counts[-1])
        ax.step(x, counts, where="post", lw=2.2, color=study.COLORS[j],
                linestyle=("-","-","--",":")[j], label=f"{label} ({counts[-1]}/20)")
    ax.set(xlim=(0,2400), ylim=(-.22,max(2,peak+.35)), xticks=[0,600,1200,1800,2400],
           title="Sustained errors", xlabel="Training update", ylabel="Runs out of 20")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    for ax, data, field, title in zip(axes[1:], (seeds,seeds,extra), ("E","final_miss","end_miss"),
                                     ("Early exposure","128 screened targets","384 additional targets")):
        vals = np.array([r[field] for r in data]).reshape(20,4)[:,:2]
        if field == "E":
            ax.set_ylabel("Expected draws through 600")
        else:
            ax.set_ylabel("Final miss probability")
            if (vals>0).all():
                ax.set_yscale("log")
                lo, hi = np.log10([vals.min(), vals.max()])
                ticks = 10.**np.arange(np.floor(lo),min(0,np.ceil(hi))+1)
                ax.set_yticks(ticks)
                ax.set_ylim(min(ticks)*.75, max(ticks)*1.3)
                ax.set_yticklabels([f"{p*100:g}%" for p in ticks])
            else:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
        for v in vals:
            ax.plot([0,1],v,color="#8c9ba7",alpha=.57,lw=1.15)
        for j in range(2):
            ax.scatter(np.full(20,j), vals[:,j], color=study.COLORS[j], edgecolor="white",lw=.45,s=28,zorder=3)
        ax.set(xlim=(-.29,1.29),title=title)
        ax.set_xticks([0,1],["A · Original","B · Reduced"])
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.17)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False)
    fig.tight_layout(rect=(0,0,1,.88))
    fig.savefig(out/"copyanchor.png",dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    out = args.archive.parent
    sha, name = (out/"copyanchor-data.sha256").read_text().split()
    assert name == args.archive.name
    runs, probes = study.replay(args.archive, args.baseline, study=copy_anchor,
                                expected_sha=sha, baseline_sha=BASELINE,
                                screen="copy.jsonl", initial_miss=.005029343479236559)
    seeds = [r[0] for r in runs]
    extra = panels(args.archive, args.baseline, seeds)
    tests, pairs, contrasts, steps, ratios = study.analyze(seeds, probes, ids=copy_anchor.SEEDS,
                                                          bootstrap=BOOTSTRAP)
    summaries, diffs = panel_stats(seeds, extra)
    diagnostics = study.diagnostics(seeds, probes, pairs)
    for key, rows in (("seeds",seeds),("pairs",pairs),("conditions",study.cells(runs)),
                      ("contrasts",contrasts),("probes",probes),("probe_effects",steps),
                      ("ratios",ratios),("extra_seeds",extra),("panels",summaries),
                      ("panel_differences",diffs), ("leave_one_out",sensitivity(seeds,extra))):
        write_csv(out/(key+".csv"),rows)
    for key, obj in (("forecasts",tests),("diagnostics",diagnostics)):
        (out/(key+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    plot(seeds, extra, out)
    print("Verified", len(runs), "runs,", len(probes), "probes and both held-out panels")
    print(json.dumps(tests,indent=2))


if __name__ == "__main__":
    main()
