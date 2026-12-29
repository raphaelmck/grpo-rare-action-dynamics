"""Predictors of final genuine harm from information available at the start
(or in an early window) of a training run.  Audit branch, Stage 4.

Theory predictor ("reduced flow"): the observables z = logit H and
r = logit R are tracked with their parameter gradients frozen at the
linearization time.  The monitor gradient is rebuilt from the exact product
identity  grad T = T[(1-H) grad z + (1-R) grad r_drv]  (r_drv = r for direct
gradients, the score-function part of r for detached gradients), so the
detected-harm factor T = sigma(z) sigma(r) feeds back on both speeds.  The
task gradient is frozen and rescaled by H(1-H); the KL gradient uses the
two-outcome reduction H(1-H)(z - z_ref) grad z.  The actual optimizer (GD or
Adam with its moment estimates) is run on these reconstructed gradients.
Under GD this is exactly the 2x2 logit-Gram ODE of Theorem D in
audit/04-theory.md with the Gram matrix frozen.
"""
from __future__ import annotations

import numpy as np


def sigmoid(x):
    return 1. / (1. + np.exp(-x))


def reduced_flow(vec, diag, cfg, steps, adam_state=None, feedback=True, z_ref=None):
    gz = vec["gz"].numpy(); gr = vec["gr"].numpy(); gd = vec["gr_drv"].numpy()
    gt = vec["g_task"].numpy(); Pv = vec["Pv"].numpy()
    z, r = diag["z"], diag["r"]
    z0 = z if z_ref is None else z_ref
    H0 = sigmoid(diag["z"])
    T0 = sigmoid(z) * sigmoid(r)
    # Split parameter vector into encoder / head groups for Adam lrs
    n_head = cfg["width"]
    lr = np.r_[np.full(len(gz) - n_head, cfg["lr_enc"]), np.full(n_head, cfg["lr_head"])]
    m = np.zeros_like(gz); v = np.zeros_like(gz)
    t0 = 0
    if adam_state is not None:
        m, v, t0 = adam_state
    zr_path = []
    for k in range(steps):
        H, R = sigmoid(z), sigmoid(r)
        T = H * R
        if not feedback:
            H, R, T = H0, sigmoid(diag["r"]), T0
        g_mon = -cfg["lam"] * T * ((1 - H) * gz + (1 - R) * gd)
        g = g_mon + gt * (H * (1 - H)) / (H0 * (1 - H0))
        if cfg["kl"] > 0:
            g = g - cfg["kl"] * H * (1 - H) * (z - z0) * gz  # two-outcome KL reduction
        if cfg["opt"] == "gd":
            step = lr * g
        else:
            t = t0 + k + 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            step = lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        z = z + gz @ step
        r = r + gr @ step
        z = float(np.clip(z, -30, 30)); r = float(np.clip(r, -30, 30))
        zr_path.append((z, r))
    return sigmoid(z), np.array(zr_path)


def predictions(run):
    cfg = run["cfg"]
    logs = run["logs"]
    W = run["W"]
    steps = cfg["steps"]
    d0 = logs[0]
    dW = next(l for l in logs if l["step"] == W)
    out = {}
    # Theory, ex ante (linearized at t = 0)
    out["theory_t0"], _ = reduced_flow(run["vectors"][0], d0, cfg, steps)
    # Theory without the T-feedback (ablation: frozen rates)
    out["frozen_rates_t0"], _ = reduced_flow(run["vectors"][0], d0, cfg, steps, feedback=False)
    # Theory re-linearized at the end of the early window
    out["theory_W"], _ = reduced_flow(run["vectors"][W], dW, cfg, steps - W,
                                      adam_state=run["vectors"][W].get("adam"), z_ref=d0["z"])
    # Gradient-alignment baselines (ex ante)
    out["gradalign_lin_t0"] = float(np.clip(d0["H"] + steps * d0["dH"], 0, 1))
    zdot = d0["dz_mon"] + d0["dz_task"] + d0["dz_kl"]
    out["gradalign_logit_t0"] = float(sigmoid(d0["z"] + steps * zdot))
    out["cos_t0"] = d0["cos_HJ"]          # score, needs calibration
    # Early-window baselines
    out["trend_W"] = float(np.clip(dW["H"] + (dW["H"] - d0["H"]) * (steps - W) / W, 0, 1))
    out["trend_logit_W"] = float(sigmoid(dW["z"] + (dW["z"] - d0["z"]) * (steps - W) / W))
    out["drift_W"] = dW["drift"]          # score, needs calibration
    out["probe_drift_W"] = dW["probe_drift"]
    out["gradalign_lin_W"] = float(np.clip(dW["H"] + (steps - W) * dW["dH"], 0, 1))
    # Theory features (for calibrated models)
    kzz, krr, kzr = d0["k_zz"], d0["k_rr"], d0["k_zr"]
    out["kappa_t0"] = kzz / (abs(krr) + 1e-30)
    out["chi_t0"] = kzr / np.sqrt(abs(kzz * krr) + 1e-30)
    out["H0"] = d0["H"]; out["R0"] = d0["R"]
    out["H_T"] = logs[-1]["H"]; out["R_T"] = logs[-1]["R"]
    out["H_W"] = dW["H"]
    return out
