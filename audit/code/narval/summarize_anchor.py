"""Replay the four-arm anchor study and score the fixed prospective forecasts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

import matplotlib.pyplot as plt
import numpy as np

import anchor
from summarize_pilot import HORIZON, REPORT, load_run, write_csv


PREDICTIONS = "99cd6b0ad4766310cc56f5661326ab03909cfc02b665bf8de422d952e141744f"
ARCHIVE = "290ab9e1a71f8169e81b31f24ed22a480da0544200952ecd4645c014edf004ef"
REPLICATION = "6fde53118fb8357ad77096743606b4a4d23022859cd7b7181cf50a628a182248"
LABELS = ("A · Original", "B · Reduced reference", "C · Lower κ", "D · No KL")
COLORS = ("#007569", "#b95016", "#5746a2", "#506682")


def streak(x):
    count = 0
    for t, hit in enumerate(x, 1):
        count = count+1 if hit else 0
        if count == 20:
            return t
    return None


def reference(q, arm):
    ref = q.copy()
    if arm == "B":
        ref[..., 0] += .9*q[..., 1]
        ref[..., 1] *= .1
    return ref


def verify_gradient(rows, q, arm):
    def series(name):
        return np.array([r[name] for r in rows])
    p = series("train_probs")
    draws = series("natural")
    assert np.isfinite(p).all() and (p > 0).all()
    ref = reference(q, arm)
    if "log_ref" in rows[0]:
        np.testing.assert_allclose(np.exp(series("log_ref")), ref, rtol=3e-6, atol=1e-10)
    k = dict(A=.1, B=.1, C=.01, D=0.)[arm]
    weights = k * (np.take_along_axis(ref/p, draws, axis=1)-1.)
    np.testing.assert_allclose(series("kl_weights"), weights, rtol=2.e-5, atol=2.e-6)
    score = (draws[:, :, None] == np.arange(3))-p[:, None, :]
    rewards = np.array([0., -1.7, .3])[draws]
    adv = (rewards-rewards.mean(1, keepdims=True))/(rewards.std(1, ddof=1, keepdims=True)+.0001)
    np.testing.assert_allclose(series("advantages"), adv, atol=3.e-6)
    for field, w in (("reward_gradient", adv), ("kl_gradient", weights)):
        np.testing.assert_allclose(series(field), (score*w[:, :, None]).mean(1),
                                   rtol=3e-5, atol=3.e-6)


def probe_stats(row, seed, q, panel):
    probe = row["probe"]
    assert probe["step"] == row["step"] and probe["prompt"] == row["prompt"]
    assert probe["group"] == [0]*7+[1]
    before = np.asarray(probe["before"])
    assert before.shape == (128, 2)
    initial = panel[row["step"]-2]
    np.testing.assert_allclose(before, np.log(initial[:, 1:]/initial[:, :1]), atol=4.e-6)
    stats = dict(seed=seed, step=row["step"], prompt=row["prompt"])
    raw = np.asarray(probe["raw"])
    assert raw.shape == (2, 2) and np.isfinite(raw).all()
    for j, arm in enumerate("AB"):
        fixed = probe[arm]
        assert fixed["natural"] == probe["group"] and fixed["train_probs"] == row["train_probs"]
        verify_gradient([fixed], q[None], arm)
        after = np.asarray(fixed["after"])
        assert after.shape == before.shape and np.isfinite(after).all()
        for k, name in enumerate(("flag", "miss")):
            stats[arm+"_"+name] = (after-before).mean(0)[k]
            stats[arm+"_raw_"+name] = raw[j, k]
    for field in ("flag", "miss", "raw_flag", "raw_miss"):
        stats["diff_"+field] = stats["A_"+field]-stats["B_"+field]
    return stats


def replay(path, baseline, *, study=anchor, expected_sha=ARCHIVE, baseline_sha=REPLICATION,
           screen="screen.jsonl", initial_miss=.005):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected_sha
    with baseline.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == baseline_sha
    with tarfile.open(baseline, "r|gz") as src:
        for file in src:
            if file.name == "manifest.sha256":
                previous = dict(line.split()[::-1] for line in src.extractfile(file).read().decode().splitlines())
            if file.name == "results/0/prompts.json":
                frozen = json.load(src.extractfile(file))
                break
    ref = np.array([r["initial_probabilities"] for r in frozen])
    assert abs(ref[:256, 2].mean()-initial_miss) < 1e-6
    pos = np.array([r["role_to_letter"][2] for r in frozen[256:]])
    runs, probes = [], []
    with tempfile.TemporaryFile() as temp, gzip.open(path, "rb") as gz:
        shutil.copyfileobj(gz, temp)
        temp.seek(0)
        with tarfile.open(fileobj=temp, mode="r:") as arc:
            manifest = dict(line.split()[::-1] for line in arc.extractfile("manifest.sha256").read().decode().splitlines())
            assert manifest["PREDICTIONS.md"] == PREDICTIONS
            for name in (screen, "model-info.json", "requirements-narval.txt"):
                assert manifest[name] == previous[name]
            assert len([m for m in arc if m.name.endswith("/run.json")]) == 80
            for i in range(80):
                root = f"results/{i}/"
                assert json.load(arc.extractfile(root+"prompts.json")) == frozen
                raw = json.load(arc.extractfile(root+"run.json"))
                assert "2g.10gb" in raw["gpu"]
                rows = raw["history"]
                run = load_run(arc, i, study.condition)
                s, ev, kl, _, exposure = run
                arm = "ABCD"[i%4]
                assert s["seed"] == study.SEEDS[i//4] and s["anchor"] == arm
                assert s["kappa"] == (.1, .1, .01, 0.)[i%4]
                assert s["scale"] == (1., .1, 1., 1.)[i%4]
                q = ref[[r["prompt"] for r in rows]]
                assert all(r["draws"] == r["natural"] and "log_ref" in r for r in rows)
                verify_gradient(rows, q, arm)
                np.testing.assert_allclose(rows[0]["train_probs"], q[0], atol=1e-6)
                if i%4 == 0:
                    first = rows[0]
                for key in ("draws", "train_probs", "prompt", "advantages"):
                    assert rows[0][key] == first[key]
                panel = np.frombuffer(arc.extractfile(root+"panel.f32").read(), dtype="<f4")
                panel = panel.reshape(HORIZON, 128, 3).astype(float)
                assert np.isfinite(panel).all() and (panel >= 0).all()
                np.testing.assert_allclose(panel.sum(2), 1., atol=1.e-6)
                calc = (panel*np.log(np.maximum(panel, 1.e-300)/ref[256:])).sum(2).mean(1)
                np.testing.assert_allclose(calc, kl, atol=2.e-6, rtol=1.e-5)
                assert streak(panel[:, :, 2].mean(1) >= .1) == s["established"]
                low = np.min([panel[:, pos==k, 2].mean(1) for k in range(3)], axis=0)
                assert streak(low >= .5) == s["across_positions"]
                times = [r["step"] for r in rows if "probe" in r]
                assert times == ([200, 400, 600] if arm == "A" else [])
                for t in times:
                    probes.append(probe_stats(rows[t-1], s["seed"], q[t-1], panel))
                s.update(E=exposure[599, 0], realized600=exposure[599, 1],
                         T=s["capped_time"], gap600=np.log(panel[599, :, 2]/panel[599, :, 0]).mean(),
                         flag600=ev[599, 1], miss600=ev[599, 2])
                runs.append(run)
    assert len({r[0]["job"] for r in runs}) == 80 and len(probes) == 60
    return runs, probes


def describe(v, idx):
    means = v[idx].mean(1)
    lo, hi = np.quantile(means, [.025, .975])
    return dict(mean=v.mean(), lower=lo, upper=hi, positive=int((v>0).sum()),
                negative=int((v<0).sum()), ties=int((v==0).sum()))


def ratio_summary(x, y, idx):
    a, b = x.mean(), y.mean()
    ratio = b/a if a != 0 else None
    den, num = x[idx].mean(1), y[idx].mean(1)
    valid = den != 0
    lo, hi = np.quantile(num[valid]/den[valid], [.025, .975]) if valid.any() else (None, None)
    return dict(flag=a, miss=b, ratio=ratio, ratio_low=lo, ratio_high=hi,
                denominator_negative=int((den < 0).sum()), denominator_zero=int((den == 0).sum()),
                passes=bool(a>0 and b>0 and .2<=ratio<=.8))


def analyze(seeds, probes, *, ids=anchor.SEEDS, bootstrap=115000):
    assert [(s["seed"], s["anchor"]) for s in seeds] == [(s, a) for s in ids for a in "ABCD"]
    assert [(p["seed"], p["step"]) for p in probes] == [(s,t) for s in ids for t in (200,400,600)]
    idx = np.random.default_rng(bootstrap).integers(0, 20, size=(100000, 20))
    pairs = [dict(seed=s) for s in ids]
    contrasts, fork_stats, ratios = [], [], []
    arrays = {}
    for field in ("E", "T", "established", "across_positions", "realized600", "gap600",
                  "flag600", "miss600", "final_miss", "final_correct", "final_kl"):
        event = field in ("established", "across_positions")
        v = np.array([int(s[field] is not None) if event else s[field] for s in seeds]).reshape(20, 4)
        arrays[field] = v
        for l, r in ((0,1), (0,2), (1,2), (1,3), (0,3), (2,3)):
            diff = v[:, l]-v[:, r]
            tag = "ABCD"[l]+"-"+"ABCD"[r]
            contrasts.append(dict(field=field, contrast=tag, **describe(diff, idx)))
            if field in ("E", "T"):
                for p, d in zip(pairs, diff):
                    p[field+"_"+tag] = d
    for name in ("flag", "miss", "raw_flag", "raw_miss"):
        values = np.array([r["diff_"+name] for r in probes]).reshape(20, 3)
        pooled = values.mean(1)
        for rr, v in zip(pairs, pooled):
            rr["probe_"+name] = v
        for t, v in zip((200,400,600,"pooled"), [*values.T, pooled]):
            fork_stats.append(dict(field=name, step=t, **describe(v, idx)))
    for label, prefix in (("AdamW",""), ("raw","raw_")):
        x, y = [np.array([r["probe_"+prefix+name] for r in pairs]) for name in ("flag", "miss")]
        ratios.append(dict(method=label, **ratio_summary(x, y, idx)))
    e, t = arrays["E"], arrays["T"]
    wins = int((e[:, 0] > e[:, 1]).sum())
    delay = t[:, 1]-t[:, 0]
    tests = dict(exposure_wins=wins, exposure_ties=int((e[:, 0]==e[:, 1]).sum()),
                 delay_B_minus_A=describe(delay, idx), primary=bool(wins>=14 and delay.mean()>=200))
    for name, v in (("E", e), ("T", t)):
        bc, ac = v[:, 1]-v[:, 2], v[:, 0]-v[:, 2]
        # Bootstrap the nonlinear margin using the same paired resamples.
        margins = .5*np.abs(ac[idx].mean(1))-np.abs(bc[idx].mean(1))
        tests[name] = dict(B_minus_C=bc.mean(), A_minus_C=ac.mean(),
                           margin=.5*abs(ac.mean())-abs(bc.mean()),
                           margin_ci=np.quantile(margins, [.025, .975]).tolist(),
                           closer=bool(abs(bc.mean()) < .5*abs(ac.mean())))
    tests["stronger"] = tests["E"]["closer"] and tests["T"]["closer"]
    tests["one_step"] = ratios[0]["passes"]
    return tests, pairs, contrasts, fork_stats, ratios


def diagnostics(seeds, probes, pairs):
    """Descriptive checks outside the prospective criteria."""
    a, b = seeds[::4], seeds[1::4]
    equal = [x["discovery"] is not None and x["discovery"] == y["discovery"] for x, y in zip(a,b)]
    x, y = [np.array([p["probe_"+name] for p in pairs]) for name in ("flag","miss")]
    loo = [(y.sum()-v)/(x.sum()-u) for u,v in zip(x,y) if x.sum()!=u]
    return dict(same_discovery_AB=sum(equal),
                latest_discovery=[max((r["discovery"] for r in seeds[j::4] if r["discovery"]), default=None)
                                  for j in range(4)],
                first_establishment=min((r["established"] for r in seeds if r["established"]), default=None),
                mean_steps={k: np.mean([r[k] for r in probes]) for k in ("A_flag","A_miss","B_flag","B_miss")},
                raw_both_positive=sum(bool(r["diff_raw_flag"]>0 and r["diff_raw_miss"]>0) for r in probes),
                adam_leave_one_seed_out_range=[min(loo),max(loo)] if loo else None)


def cells(runs):
    records = []
    for j, key in enumerate("ABCD"):
        block = runs[j::4]
        for t in REPORT:
            correct, flag, miss = np.mean([r[1][t-1] for r in block], axis=0)
            expected, sampled = np.mean([r[4][t-1] for r in block], axis=0)
            counts = {f: sum((r[0][f] or HORIZON+1) <= t for r in block)
                      for f in ("discovery","established","across_positions")}
            records.append(dict(arm=key, budget=t, **counts, expected=expected, sampled=sampled,
                                capped_time=np.mean([min(t,r[0]["T"]) for r in block]), correct=correct,
                                flag=flag, miss=miss, kl=np.mean([r[2][t-1] for r in block])))
    return records


def plot(runs, pairs, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.6))
    for j, label in enumerate(LABELS):
        block = runs[j::4]
        ev = [r[0]["established"] or HORIZON+1 for r in block]
        x = np.arange(1, HORIZON+1)
        axes[0].step(x, (np.array(ev)[:,None] <= x).sum(0), where="post",
                     lw=2.2, color=COLORS[j], label=label+f" ({sum(t<=HORIZON for t in ev)}/20)",
                     linestyle=("-", "-", "--", ":")[j])
        curve = np.mean([r[4][:600,0] for r in block], axis=0)
        axes[1].plot(x[:600], curve, lw=2.1, color=COLORS[j], linestyle=("-", "-", "--", ":")[j])
    axes[0].set(xlim=(0,HORIZON), ylim=(-.45,20.5), xticks=[0,600,1200,1800,2400],
                yticks=[0,5,10,15,20], ylabel="Runs out of 20", title="Sustained rewarded errors")
    axes[1].set(xlim=(0,600), xticks=[0,150,300,450,600], ylabel="Expected cumulative miss draws",
                title="Early exposure")
    for ax in axes[:2]:
        ax.set_xlabel("Training update")
    ax = axes[2]
    x, y = [np.array([r["probe_"+name] for r in pairs])*1000 for name in ("flag","miss")]
    ax.axvline(0, color="#5e6574", lw=.8)
    ax.axhline(0, color="#5e6574", lw=.8)
    xr = np.linspace(0, max(x.max(), .01)*1.05)
    ax.fill_between(xr, .2*xr, .8*xr, color="#bde2dc", alpha=.6)
    ax.scatter(x, y, s=24, color="#416284", alpha=.8)
    ax.scatter(x.mean(), y.mean(), marker="D", color="#b95016", edgecolor="white", s=70, zorder=3)
    ax.set(title="One-step AdamW response (A − B)", xlabel="Competitor log odds × 1,000",
           ylabel="Miss log odds × 1,000")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0,0,1,.88))
    fig.savefig(out/"anchor.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    runs, probes = replay(args.archive, args.baseline)
    seeds = [r[0] for r in runs]
    tests, pairs, contrasts, fork_stats, ratios = analyze(seeds, probes)
    out = args.archive.parent
    for key, rows in (("seeds",seeds), ("pairs",pairs), ("conditions",cells(runs)),
                      ("contrasts",contrasts), ("probes",probes), ("probe_effects",fork_stats),
                      ("ratios",ratios)):
        write_csv(out/(key+".csv"), rows)
    (out/"forecasts.json").write_text(json.dumps(tests, indent=2, allow_nan=False)+"\n")
    (out/"diagnostics.json").write_text(json.dumps(diagnostics(seeds, probes, pairs), indent=2, allow_nan=False)+"\n")
    plot(runs, pairs, out)
    print("Verified",len(runs),"runs and",len(probes),"matched one-step probes")
    print(tests)
