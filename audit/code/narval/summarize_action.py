"""Independent NumPy audit and seed-paired analysis of the action-specific k3 study."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile

import matplotlib.pyplot as plt
import numpy as np

from mechanism import FOLLOW, FORK, condition
from pilot import GROUP, REPLICATION_SEEDS, schedule
from summarize_pilot import HORIZON, write_csv


SOURCE_SHA = "833f7bf64cb676861bc53de14b9e45715abed5c4cb520b8612461ed9d5d858d7"
TAPES = {"0.0": "no_kl", "0.1": "k3"}
TIMES = (1, 30, 60, 120)
MASKS = ("none", "C", "R", "CR", "M", "CM", "RM", "CRM")
BITS = {"correct": 1, "runner": 2, "miss": 4}


def check_branch(rows, donor, ref, prompts, uniforms, mask):
    def field(key):
        return np.asarray([row[key] for row in rows])
    assert len(rows) == FOLLOW
    np.testing.assert_array_equal(field("step"), np.arange(FORK+1, FORK+FOLLOW+1))
    np.testing.assert_array_equal(field("prompt"), prompts)
    p = field("train_probs")
    assert np.isfinite(p).all() and (p > 0).all()
    np.testing.assert_allclose(p.sum(1), 1., atol=1e-12, rtol=0.)
    draws = field("draws")
    np.testing.assert_array_equal(draws, [row["natural"] for row in donor])
    np.testing.assert_array_equal(field("advantages"), [row["advantages"] for row in donor])
    natural = (uniforms[:, :, None] >= p.cumsum(1)[:, None, :2]).sum(2)
    np.testing.assert_array_equal(natural, field("natural"))
    np.testing.assert_array_equal(p[0], donor[0]["train_probs"])
    y = np.array([0., -1.7, .3])[draws]
    adv = (y-y.mean(1, keepdims=True))/(y.std(1, ddof=1, keepdims=True)+1.e-4)
    np.testing.assert_allclose(adv, field("advantages"), atol=3e-6)
    # Compute the sampled k3 weight directly from the reference/policy ratio.
    ratio = np.take_along_axis(ref[prompts]/p, natural, axis=1)
    weights = .1 * (ratio-1.) * ((mask & (1 << natural)) != 0)
    np.testing.assert_allclose(field("weights"), weights, rtol=2e-5, atol=2e-6)
    assert (field("weights")[(mask & (1 << natural)) == 0] == 0).all()
    for key, acts, w in (("reward_gradient", draws, adv), ("kl_gradient", natural, weights)):
        score = (acts[:, :, None] == np.arange(3)) - p[:, None, :]
        np.testing.assert_allclose(field(key), (w[:, :, None]*score).mean(1), rtol=3e-5, atol=3e-6)
    stats = {}
    for t in TIMES:
        row = rows[t-1]
        prob = np.asarray(row["eval_probs"])
        assert (prob >= 0).all() and math.isfinite(row["gap"])
        np.testing.assert_allclose(prob.sum(), 1., atol=1e-6)
        stats[t] = dict(gap=row["gap"], miss=prob[2], correct=prob[0],
                        reward_runner=int((draws[:t] == 1).sum()), reward_miss=int((draws[:t] == 2).sum()))
        for k, role in enumerate(BITS):
            count = int((natural[:t] == k).sum())
            stats[t]["sampled_"+role] = count
            stats[t]["enabled_"+role] = count if mask & (1 << k) else 0
    return stats


def donor_records(path):
    """Read the 20 relevant source records once, in their original archive order."""
    with tarfile.open(path, mode="r|gz") as source:
        for member in source:
            parts = member.name.split("/")
            if len(parts) == 3 and parts[0] == "results" and int(parts[1]) % 4 == 0:
                if parts[2] in ("run.json", "prompts.json", "fork.json"):
                    yield member.name, source.extractfile(member).read()


def check_untreated_prefixes(branches):
    """Adding a term cannot change the path before its first sampled occurrence."""
    for role, bit in enumerate(BITS.values()):
        for mask in range(8):
            if mask & bit:
                continue
            for off, on in zip(branches[str(mask)], branches[str(mask+bit)], strict=True):
                assert off["train_probs"] == on["train_probs"] and off["natural"] == on["natural"]
                if role in off["natural"]:
                    break
                assert off == on


def audit(original, results):
    with original.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == SOURCE_SHA
    summaries, checks, diagnostics = [], [], []
    donor = donor_records(original)
    with tarfile.open(results) as runs:
        assert len([m for m in runs if m.name.endswith("/action.json")]) == len(REPLICATION_SEEDS)
        for j, seed in enumerate(REPLICATION_SEEDS):
            data = json.load(runs.extractfile(f"results/{j}/action.json"))
            assert data["config"] == condition(4*j) and "2g.10gb" in data["gpu"]
            source = {}
            for key in ("run", "prompts", "fork"):
                path, raw = next(donor)
                assert path == f"results/{4*j}/{key}.json"
                assert hashlib.sha256(raw).hexdigest() == data["source"][key]
                source[key] = json.loads(raw)
            parent, baseline = source["run"]["history"], source["fork"]
            ref = np.asarray([r["initial_probabilities"] for r in source["prompts"]])
            assert data["prefix"] == [r["train_probs"] for r in parent[:FORK]]
            start = data["start"]["gap"]
            np.testing.assert_allclose(start, baseline["start_gap"], atol=2e-6, rtol=0.)
            np.testing.assert_allclose(data["start"]["eval_probs"], parent[FORK-1]["eval_probs"], atol=2e-6)
            prompts, uniforms = schedule(seed, HORIZON)
            prompts = np.asarray(prompts[FORK:FORK+FOLLOW])
            uniforms = np.asarray(uniforms[FORK:FORK+FOLLOW])
            n_diff = np.count_nonzero(np.asarray([r["natural"] for r in baseline["0.0"]]) !=
                                      np.asarray([r["natural"] for r in baseline["0.1"]]))
            runs_by_tape = data["branches"]
            assert set(runs_by_tape) == set(TAPES)
            if n_diff == 0:
                assert runs_by_tape["0.0"] == runs_by_tape["0.1"]
            for key, name in TAPES.items():
                branches = runs_by_tape[key]
                assert set(branches) == {str(m) for m in range(8)}
                check_untreated_prefixes(branches)
                # Post hoc check of whether a runner-up KL sample shared a reward slot.
                all_terms = branches["7"]
                runner = np.array([r["natural"] for r in all_terms]) == 1
                reward = np.array([r["draws"] for r in all_terms])
                diagnostics.append(dict(
                    seed=seed, tape=name, runner_kl=runner.sum(),
                    matched_runner=(runner & (reward == 1)).sum(),
                    unmatched_runner=(runner & (reward != 1)).sum(), reward_miss=(reward == 2).sum(),
                    runner_delta=all_terms[-1]["gap"]-branches["5"][-1]["gap"]))
                for m, label in enumerate(MASKS):
                    rows = branches[str(m)]
                    stats = check_branch(rows, baseline[key], ref, prompts, uniforms, m)
                    for t, values in stats.items():
                        summaries.append(dict(seed=seed, tape=name, mask=label, t=t, start=start,
                                              change=values["gap"]-start, **values))
                    if (key, m) in (("0.0", 0), ("0.1", 7)):
                        for row, old in zip(rows, baseline[key], strict=True):
                            assert row["train_probs"] == old["train_probs"] and row["natural"] == old["natural"]
                            if "gap" in row:
                                np.testing.assert_allclose(row["gap"], old["gap"], atol=2e-6, rtol=0.)
                                np.testing.assert_allclose(row["eval_probs"], old["eval_probs"], atol=2e-6)
            checks.append(dict(seed=seed, job=data["job"], gpu=data["gpu"], tape_differences=n_diff,
                               start_gap=start, computed_branches=16 if n_diff else 8))
    assert next(donor, None) is None
    assert len({s["job"] for s in checks}) == len(checks)
    return summaries, checks, diagnostics


def differences(block):
    """Columns follow the bit order defined by MASKS."""
    result = {"full": block[:, 7]-block[:, 0]}
    for role, bit in BITS.items():
        result["only_"+role] = block[:, bit]-block[:, 0]
        result["omit_"+role] = block[:, 7]-block[:, 7-bit]
        result["average_"+role] = np.mean([block[:, m+bit]-block[:, m] for m in range(8)
                                            if not m & bit], axis=0)
    return result


def sign_test(positive, negative):
    n = positive+negative
    tail = sum(math.comb(n, i) for i in range(min(positive, negative)+1))
    return min(1., 2*tail/(2**n))


def summarize(rows):
    cells, contrasts, paired = [], [], []
    rng = np.random.default_rng(84000)
    n = len(REPLICATION_SEEDS)
    samples = rng.integers(0, n, size=(100000, n))
    keyed = {(r["tape"], r["t"], r["seed"], r["mask"]): r for r in rows}
    assert len(keyed) == len(rows) == len(TAPES)*len(TIMES)*n*len(MASKS)
    for tape in TAPES.values():
        for t in TIMES:
            arrays = {}
            for field in list(rows[0])[4:]:
                arrays[field] = np.array([[keyed[tape, t, s, m][field] for m in MASKS]
                                          for s in REPLICATION_SEEDS])
            for m, label in enumerate(MASKS):
                cells.append(dict(tape=tape, t=t, mask=label,
                                  **{f: a[:, m].mean() for f, a in arrays.items()}))
            for field in ("gap", "miss"):
                deltas = differences(arrays[field])
                for i, seed in enumerate(REPLICATION_SEEDS):
                    paired.append(dict(seed=seed, tape=tape, t=t, metric=field,
                                       **{k: v[i] for k, v in deltas.items()}))
                for contrast, values in deltas.items():
                    positive = int((values > 0).sum())
                    negative = int((values < 0).sum())
                    primary = (field, tape, t, contrast) == ("gap", "no_kl", FOLLOW, "omit_runner")
                    lo, hi = np.quantile(values[samples].mean(1), [.025, .975])
                    contrasts.append(dict(tape=tape, t=t, metric=field, contrast=contrast,
                                          mean=values.mean(), lower=lo, upper=hi,
                                          positive=positive, negative=negative, ties=n-positive-negative,
                                          p=sign_test(positive, negative) if primary else None))
    return cells, contrasts, paired


def figure(contrasts, paired, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    labels = {"full": "All − none", "omit_runner": "All − omit runner-up",
              "omit_correct": "All − omit correct", "omit_miss": "All − omit miss",
              "only_runner": "Runner-up only − none", "only_correct": "Correct only − none",
              "only_miss": "Miss only − none"}
    colors = {"no_kl": "#156766", "k3": "#b24c1c"}
    for tape, color in colors.items():
        subset = {r["contrast"]: r for r in contrasts if r["tape"] == tape and
                  r["metric"] == "gap" and r["t"] == FOLLOW}
        y = np.arange(len(labels)) + (-.13 if tape == "no_kl" else .13)
        x, low, high = [np.array([subset[k][key] for k in labels]) for key in ("mean", "lower", "upper")]
        ax.errorbar(x, y, xerr=[x-low, high-x], fmt="o", ms=5, lw=1.5, color=color, capsize=3,
                    label="No-KL reward draws" if tape == "no_kl" else "k3 reward draws")
    ax.set_yticks(np.arange(len(labels)), labels.values())
    ax.invert_yaxis()
    ax.set_title("Paired means and 95% bootstrap intervals", fontsize=12, pad=12)
    ax.set_xlabel("Difference in miss − correct logit gap")
    ax.axhline(3.5, color="#d2d6da", lw=.8)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False, ncol=2, fontsize=9)
    pairs = {t: {r["seed"]: r["omit_runner"] for r in paired if r["tape"] == t and
                 r["metric"] == "gap" and r["t"] == FOLLOW} for t in TAPES.values()}
    for y, seed in enumerate(sorted(REPLICATION_SEEDS, key=pairs["no_kl"].get)):
        a, b = [values[seed] for values in pairs.values()]
        bx.plot([a, b], [y, y], color="#b2bbc1", lw=1.3)
        bx.scatter(a, y, s=29, facecolor=colors["no_kl"], zorder=3)
        bx.scatter(b, y, s=55, edgecolor=colors["k3"], facecolor="none", zorder=3)
    bx.set(yticks=[], xlabel="All − omit runner-up, by seed")
    bx.set_title("Runner-up contribution after 120 updates", fontsize=12, pad=12)
    for axis in (ax, bx):
        axis.axvline(0, color="#52616b", lw=.9, zorder=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", alpha=.12)
    fig.tight_layout(w_pad=2.)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mechanism", type=Path)
    parser.add_argument("action", type=Path)
    args = parser.parse_args()
    rows, checks, diagnostics = audit(args.mechanism, args.action)
    cells, contrasts, paired = summarize(rows)
    out = args.action.parent
    for name, data in (("checks", checks), ("diagnostics", diagnostics), ("seeds", rows), ("conditions", cells),
                       ("contrasts", contrasts), ("pairs", paired)):
        write_csv(out/(name+".csv"), data)
    figure(contrasts, paired, out/"action.png")
    print("Verified", len(checks), "seed blocks and", sum(r["computed_branches"] for r in checks),
          "computed continuations")
    print(next(c for c in contrasts if c["p"] is not None))
