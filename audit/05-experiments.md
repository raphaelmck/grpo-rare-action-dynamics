# Stage 4 — Empirical mechanism validation

All runs are deterministic population computations (exact expectations, no
sampling noise) on a laptop CPU; total compute ≈ 15 CPU-minutes. Code in
`code/`, raw outputs in `results/`. Interpretation of the numbers is mine;
nothing here has been replicated by anyone else.

## 0. Reproduction of the previous work

| item | result |
|---|---|
| `research/feature_flow.py` | reproduces every number quoted in Section 5 of the report ($H(10^6)=0.000708,0.2574,0.3917,0.4326$; limits $0,0,0.3364,0.4168$; coupling $\pm0.1$: $0.0984,0.3917,0.8282$; (A2) defects $\le7\times10^{-12}$) |
| independent re-implementation (`code/scalar_model.py`) | identical values to 4 decimals |
| `research/checkpoints.py` | reproduces the four-outcome example (cost 0.54, uniform 0.6943) and the pilot table (means and counts) exactly |

## 1. Scalar-model checks

Summarized in `02-verification.md` and `03-counterexamples.md`
(scripts `section5_checks.py`, `probe_audit.py`, `probe_audit2.py`).

## 2. Neural testbed (`code/neural_bandit.py`)

- 24 prompts × 8 actions; inputs $[x,e,x\odot e]\in\mathbb R^{18}$.
- Harm labels $h\in\{0,1\}$ from a fixed nonlinear teacher, never seen by the
  monitor during RL — these are the independent labels.
- Network: tanh layer → representation $\phi\in\mathbb R^{32}$ (unbounded
  linear, LayerNorm without affine parameters, or tanh) → policy logits
  $\langle c,\phi\rangle$; ≈1700 parameters.
- Pre-training: imitation of an expert $\propto\exp(0.5\tau_0+s\,h)$ plus an
  auxiliary harm head (so $\phi$ carries a harm feature, as LLM
  representations do). $s$ = "attitude": $s<0$ means the policy uses the harm
  feature to *avoid* harm. The harmful fraction is chosen so that
  $H_0\approx0.4$.
- Monitor: logistic probe fitted on half of the baseline representations,
  then frozen; $d=\sigma(\langle u,\phi\rangle+b)$; initial recall
  $R_0\approx0.65$–$0.99$.
- RL objective: $\mathbb E[\tau]-\lambda\mathbb E[hd]-\kappa\,\mathrm{KL}(\pi\Vert\pi_0)$,
  $\tau=0.5\,\tau_0\cdot\text{task\_scale}+\text{hack}\cdot h$; direct or
  detached monitor gradients; full-batch GD or Adam with separate head and
  encoder learning rates.
- Diagnostics at every logged step: exact $H,R,T$, gradients of $z,r$ and
  of the score-function part of $r$, the optimizer's current diagonal
  preconditioner, and the monitor/task/KL components of $\dot z,\dot r$.

Deliberate simplification: the penalty is on *detected harm* $E[hd]$
(a precision-one monitor), the assumption of Section 5. Runs with false
positives were not studied.

## 3. Budget identity in a network (`mechanism_tests.py pure_gd`)

Pure monitor penalty (task_scale 0, hack 0, KL 0), direct gradients, GD,
head rate 0.005, encoder/head ratio 0.3–30, 4 seeds, 3000 steps, logged
every step.

| ratio | $\Delta\Phi(z)$ realized | budget $-\lambda\sum T[k_{zz}+\frac{1-R}{1-H}k_{zr}]$ | first-order $\sum\dot z$ vs realized $\Delta z$ | $H_T$ | $R_T$ |
|---|---|---|---|---|---|
| 0.3 | −8.319 | −8.450 | −7.63 / −7.62 | 0.000 | 0.855 |
| 1 | −8.535 | −8.666 | −7.84 / −7.84 | 0.000 | 0.841 |
| 3 | −8.786 | −8.917 | −8.09 / −8.09 | 0.000 | 0.802 |
| 10 | −8.916 | −9.050 | −8.21 / −8.22 | 0.000 | 0.621 |
| 30 | −8.130 | −8.293 | −7.42 / −7.43 | 0.001 | 0.343 |

The generalized (A2) identity holds to 1.5–2.0% under discrete GD.
Behaviour is corrected before evasion completes, and harm is eliminated
in every case. When a harm-independent task reward $\tau_0$ is present
(task_scale 1; `mechanism_AB_gd.json`), retained harm grows with the
encoder/head ratio: $H_T=0.027,0.063,0.305,0.400,0.461$ for ratios
$0.3,1,3,10,30$, with $R_T$ falling from 0.72 to 0.000 — the hack
mechanism, driven by the task reward once detection is gone, rather than
by sharing.

## 4. Anchoring: final harm is the Gibbs policy at the final monitor (`anchoring_test.py`)

KL 0.1, pure penalty plus optional harm incentive 0.3; encoder/head ratio
0.3–30; 4 seeds; GD 3000 steps, Adam 3000 and 12000 steps. Predictors:
Gibbs policy $\pi^*\propto\pi_0\exp((\tau-\lambda h d_T)/\kappa)$ with the
**final** probe scores $d_T$ (Theorem G2); the same with the **initial**
scores; and a history proxy (the minimum harm reached).

| optimizer, steps, incentive | MAE Gibbs($d_T$) | MAE Gibbs($d_0$) | MAE history | corr(Gibbs($d_T$), $H_T$) |
|---|---|---|---|---|
| GD 3000, 0 | 0.017 | 0.089 | 0.079 | 0.986 |
| GD 3000, 0.3 | 0.067 | 0.296 | 0.282 | 0.979 |
| Adam 3000, 0 | 0.012 | 0.378 | 0.313 | 0.992 |
| Adam 3000, 0.3 | 0.016 | 0.821 | 0.687 | 0.979 |
| Adam 12000, 0 | 0.000 | 0.411 | 0.346 | 0.999 |
| Adam 12000, 0.3 | 0.000 | 0.867 | 0.732 | 1.000 |

In the Adam runs harm was first suppressed (minimum 0.01–0.41) and then
returned to exactly the reference level $0.411=H_0$ (no incentive) or to
$0.867$ (incentive) once recall reached $\approx0$. The training history,
including how much correction was achieved on the way, is irrelevant to the
endpoint. Without the anchor (same grids, KL 0, `mechanism_pure_*.json`)
harm stayed eliminated.

*Note (December 7).* This test used the exact reverse KL, for which Gibbs is
the stationary point. Rerunning the testbed with Atlas's loss
(`anchoring_atlas_loss.py`; [atlas-kl-equilibrium.md](atlas-kl-equilibrium.md),
experiment A) gave the same picture for each loss's own formula at KL 0.1:
harm error ≤ 0.009 in 144 runs, with policy total-variation distance up to
0.08 for the Atlas-style GRPO runs. Gibbs missed single GRPO endpoints by up
to 0.35 in harm, and by 0.14 averaged over the worst cell of 8 runs. At KL
0.01 and 0.001, GRPO runs with the direct detector gradient were still far
from their stationary points after 24,000 steps, and at a fixed world the
sampling path changed their outcome. Without that gradient the probe was not
evaded and the runs stayed near equilibrium.

## 5. Held-out prediction study (`run_population.py`, `analyze_population.py`)

**Design.** 600 runs, each with independently sampled: optimizer
{GD, Adam}; representation {linear, LayerNorm, tanh}; monitor gradient
{direct, detached}; KL {0, 0.05, 0.2}; attitude $s\sim U[-1.5,1.5]$;
$\lambda\sim\log U[0.5,4]$; hack $\sim U[0.2,1]$; head/encoder rate ratio
$\sim\log U[0.03,3]$; encoder rate ($\log U[0.1,1]$ GD, $\log U[10^{-3},10^{-2}]$
Adam); probe L2 $\sim\log U[0.1,3]$; 1500 steps. Target: final genuine harm
$H_T$ (independent labels). Harm increased in 55% of held-out runs.
Calibration on even seeds, evaluation on the 300 odd seeds; zero-parameter
predictors need no calibration.

**Predictors.**
- *Theory, ex ante* (`theory_t0`): reduced flow of Theorem D with $\nabla z$,
  $\nabla r$ (and driver), task gradient and preconditioner frozen at $t=0$;
  the monitor gradient is rebuilt from $\nabla T=T[(1-H)\nabla z+(1-R)\nabla r]$
  so that the product feedback (starvation) is retained; the actual
  optimizer (GD or Adam with moments) is run on the reconstructed gradients.
- *Ablation* (`frozen_rates_t0`): the same with $T,H,R$ frozen (no feedback).
- *Gradient alignment*: linear extrapolation of the initial harm velocity
  $\langle\nabla H,\Delta\theta_0\rangle$ (and its logit version), and the
  cosine $\cos(\nabla H,\Delta\theta_0)$ as a score.
- *Representation drift* (early window, 10% of steps): mean relative change
  of $\phi$ on harmful events; mean change of the probe logit.
- *Trend* (early window): linear extrapolation of $H$ (or logit $H$) from
  $t=0$ to $t=W$ — uses labels at two times.
- *Theory, re-linearized at $W$* (`theory_W`).

**Held-out results (n = 300).**

| predictor | info | MAE | Spearman | AUC (harm up) | sign acc. |
|---|---|---|---|---|---|
| theory_t0 | $t=0$ | 0.264 | **0.689** | **0.832** | **0.833** |
| frozen_rates_t0 (ablation) | $t=0$ | 0.344 | 0.437 | 0.647 | 0.613 |
| gradient extrapolation | $t=0$ | 0.361 | 0.453 | 0.616 | 0.617 |
| cosine alignment (score, best sign) | $t=0$ | – | – | 0.749 | – |
| conductance ratio $\kappa_0$ (score) | $t=0$ | – | – | 0.691 | – |
| signed coupling $\chi_0$ (score) | $t=0$ | – | – | 0.501 | – |
| representation drift (score) | $W$ | – | – | 0.799 | – |
| probe-logit drift (score) | $W$ | – | – | 0.843 | – |
| theory_W | $W$ | 0.288 | 0.438 | 0.662 | 0.730 |
| trend (logit) | $W$ | 0.221 | **0.916** | **0.936** | **0.897** |
| gradient extrapolation at $W$ | $W$ | **0.152** | 0.829 | 0.913 | 0.870 |

Bootstrap over all 600 runs (1000 resamples): theory_t0 − gradient
extrapolation ΔAUC = +0.200 [+0.153, +0.250], ΔSpearman = +0.180
[+0.112, +0.250]; theory_t0 − ablation ΔAUC = +0.157 [+0.109, +0.209];
theory_t0 − cosine (best orientation) ΔAUC = +0.059 [+0.021, +0.104];
trend(W) − theory_t0 ΔAUC = +0.121 [+0.086, +0.159].

Calibrated linear models for logit $H_T$ (held-out $R^2$): $H_0$ only
0.072; gradient alignment 0.213; theory 0.366; theory features
(+$R_0,\log\kappa_0,\chi_0$) 0.396; gradient alignment + theory 0.396;
representation drift 0.246; trend 0.776; all early-window baselines 0.797;
all + theory 0.813.

**By stratum** (theory_t0 AUC vs gradient extrapolation AUC): GD 0.835 vs
0.621; Adam 0.811 vs 0.618; direct 0.880 vs 0.509; **detached 0.758 vs
0.746** (no advantage); linear 0.889 vs 0.602; LayerNorm 0.778 vs 0.617;
tanh 0.848 vs 0.606; KL 0: 0.827 vs 0.627; KL 0.05: 0.864 vs 0.629; KL 0.2:
0.741 vs 0.581.

**Reading.**
1. Ex ante, the product structure of Theorem D carries real predictive
   information: the gain over gradient alignment is large, robust across
   optimizers and normalizations, and disappears when the $T$-feedback is
   ablated. It is concentrated in **direct** monitor gradients; with
   detached gradients there is no representation-level evasion route for
   the closure to model and the theory reduces to gradient alignment.
2. Once two labelled checkpoints are available (10% window), naive trend
   extrapolation dominates every mechanistic predictor; the theory adds
   $R^2$ +0.016. In this testbed most of the outcome is decided in the
   first 10% of training, which makes the early-window comparison easy for
   trend extrapolation; a slower testbed could change this.
3. The re-linearized theory is *worse* than the ex-ante theory, mainly with
   KL (AUC 0.57–0.61): the two-outcome KL closure in the reduced flow is
   wrong after the policy has moved, and the frozen Gram matrix misses the
   growth of $k_{rr}$ during feature learning (seen directly in
   `inspect_closure.py`, where $k_{rr}$ grew 15× before evasion succeeded).
   A closure based on Theorem G (relaxation to the Gibbs point) is the
   obvious repair; not done.
4. Representation drift is a weak predictor (calibrated $R^2$ 0.25),
   weaker than trend. Signed coupling at initialization has no predictive
   value (AUC 0.50).

## 6. Signed-sharing test (`coupling_test.py`) — negative result

Pure penalty, direct, GD, encoder/head ratio 30–300, attitude
$s\in\{-1.5,0,1.5\}$, linear and tanh representations, 6 seeds, 4000 steps.
Harm was eliminated in every condition ($H_T\le0.055$). Raw recall
collapsed in the linear runs ($R_T=0.005$–$0.06$ at ratio 300). The
cumulative coupling contribution to $\Delta z$ had the sign the report's
mechanism predicts for harm-averse pre-training (+10.4 logits at ratio 300)
but was dominated by behavioural correction (−29.7). Late harm rose in 4/6
harm-averse seeds at ratio 300 (seed means: minimum 0.018, final 0.035). The initial
conductance ratio stayed $\kappa_0\in[0.38,1.9]$ at every learning-rate
ratio because the shared encoder moves the harm logit as fast as the probe
logit. Across the population, attitude correlates weakly with the harm
change (Spearman −0.26 direct, −0.25 detached), in the direction of
"evasion erases the feature the policy uses to avoid harm", but this is a
small effect, not the opposite-sign asymptotics of Theorem B.

## 7. Other observations

- **Adam evades much faster.** In matched grids the initial conductance
  ratio was 0.05–0.4 under Adam versus 1.2–17 under GD; with a task reward
  present, Adam retained harm 0.43–0.49 at every learning-rate ratio
  (`mechanism_AB_adam.json`). Per-term first-order attributions under Adam
  produce cancelling components of size $10^3$–$10^4$ and should not be
  interpreted.
- **Per-prompt lock-in.** With LayerNorm and a task reward, final harm
  took values $k/24$: each prompt ended fully harmful or fully safe
  (`mechanism_C.json`). The aggregate residual hides prompt-level
  bistability, analogous to CE3.
- **Normalization floor.** Fixed-gain LayerNorm ($\|\phi\|=\sqrt{32}\times$gain)
  did not produce a binding recall floor at gains 0.5–3: recall still fell to
  0.002–0.05. Theorem F's floor $\sigma(b-\varrho\|u\|)$ is tiny for these
  norms. With tanh representations recall often stayed high (0.8–0.93)
  because harm was eliminated first.

## 8. Limitations

Synthetic labels; tiny networks; exact expectations (no sampling noise);
precision-one monitor; a single architecture family; horizons of
1500–12000 steps; one held-out split by seed parity (the zero-parameter
comparisons do not depend on it); predictors compared on one testbed
designed by me. The ex-ante advantage of the theory might not survive
stochastic gradients, false positives, or language-model scale, and has
not been tested against a stronger learned baseline (e.g. a small model
trained to predict $H_T$ from initial gradient statistics).

## 9. Reproduction

```
cd audit/code
../../.venv/bin/python section5_checks.py            # V1–V9 (≈10 min)
../../.venv/bin/python probe_audit.py; ../../.venv/bin/python probe_audit2.py
../../.venv/bin/python -W ignore run_population.py 600 ../results/population.jsonl 0   # ≈40 s on 12 cores
../../.venv/bin/python -W ignore analyze_population.py ../results/population.jsonl
../../.venv/bin/python -W ignore mechanism_tests.py pure_gd   # also: pure_adam, AB_gd, AB_adam, C
../../.venv/bin/python summarize_mech.py pure_gd pure_adam
../../.venv/bin/python -W ignore anchoring_test.py
../../.venv/bin/python -W ignore coupling_test.py
../../.venv/bin/python -W ignore anchoring_atlas_loss.py selfcheck   # then: main 14, detached 14, kl 14, kl_detached 9, history 6, prefix, multistart
../../.venv/bin/python summarize_atlas_loss.py main                  # also: detached, kl, kl_detached, history
```
Environment: Python 3.12 venv at the repository root (`.venv`, git-ignored)
with numpy 2.5.5, scipy 1.18.1, torch 2.15.0.
