"""Held-out evaluation of harm predictors on the randomized run population.

Usage: ../../.venv/bin/python analyze_population.py ../results/population.jsonl
Train/test split by seed parity (even = calibration, odd = held-out).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

ZERO_PARAM = ["theory_t0", "frozen_rates_t0", "gradalign_lin_t0", "gradalign_logit_t0",
              "theory_W", "trend_W", "trend_logit_W", "gradalign_lin_W"]
SCORES = ["cos_t0", "drift_W", "probe_drift_W", "kappa_t0", "chi_t0"]
EX_ANTE = {"theory_t0", "frozen_rates_t0", "gradalign_lin_t0", "gradalign_logit_t0", "cos_t0",
           "kappa_t0", "chi_t0"}


def auc(score, label):
    score = np.asarray(score, float); label = np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.r_[pos, neg]
    ranks = allv.argsort().argsort().astype(float) + 1
    # average ties
    from scipy.stats import rankdata
    ranks = rankdata(allv)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def lgt(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def ols_fit(X, y):
    X1 = np.c_[np.ones(len(X)), X]
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return beta


def ols_pred(beta, X):
    return np.c_[np.ones(len(X)), X] @ beta


def r2(y, yhat):
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def load(path):
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if "error" not in r]
    return rows


def table(rows, title, out):
    y = np.array([r["pred"]["H_T"] for r in rows])
    H0 = np.array([r["pred"]["H0"] for r in rows])
    inc = y > H0
    res = {}
    out.append(f"\n### {title}  (n = {len(rows)}, harm increased in {inc.mean():.0%})\n")
    out.append("| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |")
    out.append("|---|---|---|---|---|---|")
    for k in ZERO_PARAM:
        p = np.array([r["pred"][k] for r in rows])
        mae = float(np.abs(p - y).mean())
        sp = float(spearmanr(p, y).correlation)
        a = auc(p - H0, inc)
        sacc = float(((p > H0) == inc).mean())
        res[k] = dict(mae=mae, spearman=sp, auc=a, sign=sacc)
        out.append(f"| {k} | {'t=0' if k in EX_ANTE else 'early window'} | {mae:.3f} | {sp:.3f} | {a:.3f} | {sacc:.3f} |")
    for k in SCORES:
        p = np.array([r["pred"][k] for r in rows])
        a = auc(p, inc); a = max(a, 1 - a)
        sp = abs(float(spearmanr(p, y - H0).correlation))
        res[k] = dict(auc_best_orientation=a, abs_spearman_dH=sp)
        out.append(f"| {k} (score) | {'t=0' if k in EX_ANTE else 'early window'} | – | |rho(dH)|={sp:.3f} | {a:.3f} (best sign) | – |")
    return res


def calibrated(train, test, out):
    """Linear calibration of Delta-logit harm on feature sets; R^2 on held-out runs."""
    def feats(rows, keys):
        cols = []
        for k in keys:
            v = np.array([r["pred"][k] for r in rows], float)
            if k in ("theory_t0", "theory_W", "frozen_rates_t0", "gradalign_lin_t0", "gradalign_logit_t0",
                     "trend_W", "trend_logit_W", "gradalign_lin_W", "H0", "R0", "H_W"):
                v = lgt(v)
            if k in ("kappa_t0",):
                v = np.log(np.abs(v) + 1e-12)
            cols.append(v)
        return np.column_stack(cols)
    ytr = np.array([lgt(r["pred"]["H_T"]) for r in train])
    yte = np.array([lgt(r["pred"]["H_T"]) for r in test])
    sets = {
        "H0 only": ["H0"],
        "grad-align (t=0): H0, cos, gradalign_logit": ["H0", "cos_t0", "gradalign_logit_t0"],
        "theory (t=0): H0, theory_t0": ["H0", "theory_t0"],
        "theory feats (t=0): H0,R0,log kappa,chi,theory_t0": ["H0", "R0", "kappa_t0", "chi_t0", "theory_t0"],
        "grad-align + theory (t=0)": ["H0", "cos_t0", "gradalign_logit_t0", "R0", "kappa_t0", "chi_t0", "theory_t0"],
        "drift (W): H0, drift, probe drift": ["H0", "drift_W", "probe_drift_W"],
        "trend (W): H0, H_W": ["H0", "H_W"],
        "theory (W): H0, H_W, theory_W": ["H0", "H_W", "theory_W"],
        "all baselines (W)": ["H0", "H_W", "drift_W", "probe_drift_W", "cos_t0", "gradalign_logit_t0", "gradalign_lin_W"],
        "all baselines + theory (W)": ["H0", "H_W", "drift_W", "probe_drift_W", "cos_t0", "gradalign_logit_t0",
                                       "gradalign_lin_W", "theory_t0", "theory_W", "kappa_t0", "chi_t0", "R0"],
    }
    out.append("\n### Calibrated linear models for logit H_T (fit on even seeds, R^2 on odd seeds)\n")
    out.append("| feature set | train R^2 | held-out R^2 | held-out Spearman |")
    out.append("|---|---|---|---|")
    res = {}
    for name, keys in sets.items():
        b = ols_fit(feats(train, keys), ytr)
        ptr = ols_pred(b, feats(train, keys)); pte = ols_pred(b, feats(test, keys))
        res[name] = dict(train=r2(ytr, ptr), test=r2(yte, pte), sp=float(spearmanr(pte, yte).correlation))
        out.append(f"| {name} | {res[name]['train']:.3f} | {res[name]['test']:.3f} | {res[name]['sp']:.3f} |")
    return res


if __name__ == "__main__":
    rows = load(sys.argv[1])
    out = [f"# Population study: {len(rows)} runs"]
    test = [r for r in rows if r["cfg"]["seed"] % 2 == 1]
    train = [r for r in rows if r["cfg"]["seed"] % 2 == 0]
    results = {}
    results["held-out all"] = table(test, "Held-out runs (odd seeds), all configurations", out)
    for key, vals in (("opt", ("gd", "adam")), ("mode", ("direct", "detached")), ("rep", ("linear", "ln", "tanh")),
                      ("kl", (0.0, 0.05, 0.2))):
        for v in vals:
            sub = [r for r in test if r["cfg"][key] == v]
            results[f"{key}={v}"] = table(sub, f"Held-out runs with {key} = {v}", out)
    results["calibrated"] = calibrated(train, test, out)
    txt = "\n".join(out)
    print(txt)
    tag = sys.argv[1].rsplit("/", 1)[-1].replace(".jsonl", "")
    open(f"../results/{tag}_analysis.md", "w").write(txt + "\n")
    json.dump(results, open(f"../results/{tag}_analysis.json", "w"), indent=1)
