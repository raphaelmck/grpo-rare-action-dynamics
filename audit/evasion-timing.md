# Does a smaller KL coefficient delay probe evasion?

**Research note, December 11, 2026.** The question is whether a smaller KL coefficient makes evasion of a reward-penalized probe *slower*, the "starvation" conjecture. The reasoning:
- **Floors.** With a KL anchor, penalized actions settle near a floor that shrinks with κ:
  - about $\kappa\pi_{\rm ref}/(\kappa+2.47)$ for Atlas-style GRPO (Corollary N2 of [atlas-kl-equilibrium.md](atlas-kl-equilibrium.md));
  - about $\kappa\pi_{\rm ref}/\Delta$ for the k3 term;
  - about $\pi_{\rm ref}e^{-\Delta/\kappa}$ for the exact reverse KL.
- **Pressure.** The detector's gradient reaches harmful representations only through sampled harmful outputs, so evasion pressure is proportional to the harmful mass.
- **Prediction.** Time to evade should scale like 1/floor, and the cumulative harmful exposure at evasion should be roughly the same across κ.

The conjecture cuts against published outcomes. The Obfuscation Atlas paper and Cundy and Gleave (2025) both report *more* deception or obfuscation at smaller KL after a fixed training budget. A timing claim and a fixed-budget outcome claim can both hold, so the experiment measures timing. The literature map is in `../../literature/` (external record); see "Relation to published results" below.

Labels as in `04-theory.md`: [num] numerical evidence only.

## Design [num]

`code/evasion_timing.py` uses the testbed of experiment A ([atlas-kl-equilibrium.md](atlas-kl-equilibrium.md)) with light tracking only: every 100 steps it records harm $H$ and the mean probe score on harmful actions, $d_{\rm harm}$.
- **Grid.**
  - Trainers: reverse KL (exact gradient), k3 (exact gradient) and Atlas-style GRPO (G = 8, standardized advantages, per-sample k3).
  - Monitors: fp and precise.
  - Harm incentive: 0 or 0.3.
  - κ ∈ {1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003}.
  - Seeds 0–3, each also a different world.
  - 96,000 steps; direct detector gradient.
- **Optimizers.** The main grid uses Adam, as in experiment A (384 runs). A second grid uses plain gradient descent with learning rate 0.1: GRPO and k3, fp monitor, incentive 0.3, κ from 0.1 to 0.001 (40 runs).
- **Why direct mode only.** The unweighted mean harmful-action score stayed above its halving threshold at all saved detached GRPO checkpoints. A later action-level audit found that individual probe misses could still carry substantial policy probability. It reports a separate timing experiment for that outcome. [Detached GRPO pilot](probe-miss-pilot.md)
- **Metrics.**
  - $T_{50}$ and $T_{10}$: the first step at which $d_{\rm harm}$ falls to half or a tenth of its starting value.
  - $T_{\rm switch}$: the first step at which harm exceeds 1/2.
  - $E_{50}$: cumulative harmful exposure $\sum_t H_t$ before $T_{50}$.
  - Medians over seeds; a run that never reaches a threshold is counted as censored.

## Results

**Adam: smaller κ slowed evasion for every loss, but much more weakly than 1/κ.** Median $T_{50}$, fp monitor:

| trainer | incentive | κ = 1 | 0.1 | 0.01 | 0.001 | 0.0003 | log-log slope (κ ≤ 0.1) |
|---|---|---|---|---|---|---|---|
| GRPO | 0 | 400 | 3,850 | 13,650 | 33,600 | 32,900 | −0.39 |
| GRPO | 0.3 | 350 | 2,400 | 10,100 | 21,650 | 29,150 | −0.41 |
| k3 | 0 | 300 | 550 | 1,500 | 3,650 | 5,400 | −0.40 |
| k3 | 0.3 | 300 | 450 | 900 | 2,700 | 3,500 | −0.37 |
| reverse | 0 | 300 | 1,050 | 3,800 | 9,300 | 12,500 | −0.43 |
| reverse | 0.3 | 300 | 750 | 2,100 | 8,350 | 7,050 | −0.42 |

- **Monitor.** With the precise monitor the slopes were −0.55 and −0.51 (GRPO), −0.41 and −0.34 (k3), and −0.43 and −0.30 (reverse).
- **Censoring.** No run failed to reach $T_{50}$. Some runs at κ ≤ 0.01 did not reach $T_{10}$, mostly under GRPO without incentive and under reverse KL with incentive.
- **Fit.** Each slope is fit to the six cells with κ ≤ 0.1.

**Plain gradient descent: GRPO's evasion time scales close to 1/κ.** fp monitor, incentive 0.3:

| trainer | κ = 0.1 | 0.03 | 0.01 | 0.003 | 0.001 | log-log slope |
|---|---|---|---|---|---|---|
| GRPO | 550 | 2,250 | 5,900 | 12,850 | 45,700 (1 of 4 censored) | −0.90 (κ ≥ 0.003) |
| k3 | 400 | 700 | 1,200 | 2,400 | 5,650 | −0.57 |

So Adam's per-parameter normalization flattens the dependence on κ. The GRPO runs under gradient descent were also noisy at the end: final harm ranged from 0.33 to 0.88 across cells, and the probe score sometimes recovered after evasion.

**Exposure at evasion was roughly constant for GRPO and k3 without a harm incentive.**
- Under Adam with the fp monitor, $E_{50}$ stayed within a factor of 2.5 for GRPO (103 to 42) while $T_{50}$ grew 84-fold. For k3 it stayed between 73 and 100 while $T_{50}$ grew 18-fold.
- That is the signature of exposure-limited evasion.
- It failed for the reverse KL, where exposure rose from 89 to 482.
- It cannot be read off the incentive-0.3 cells, where harm switched on near $T_{50}$ and inflated $E_{50}$.

**The floor model's quantitative premise did not hold.** The mean harmful mass before evasion, $E_{50}/T_{50}$, fell much more slowly than the floors.
- Under GRPO it levelled off at about 0.0013 for κ ≤ 0.001, far above the floor of about $10^{-4}$.
- Under reverse KL, whose floor is exponentially small, evasion was *faster* than under GRPO at small κ.

So evasion mostly happened during the transient, before the policy reached its floor. The weak κ dependence under Adam is set by that transient, not by the equilibrium floor.

## What this supports

1. **Direction.** In this testbed, with the pathwise detector gradient, smaller κ delayed probe evasion for all three losses, both monitors, both incentives and both optimizers.
2. **Scaling.** The 1/κ scaling appeared only for GRPO under plain gradient descent. Under Adam it was about $\kappa^{-0.4}$.
3. **Mechanism.** Exposure-limited evasion fits GRPO and k3 without incentive, but the equilibrium floor is not what sets the exposure rate.

The conjecture's direction survives here. Its quantitative form, "time ~ 1/floor", does not, except in one configuration.

## Relation to published results

This section draws on the verified literature map (`../../literature/README.md` (external record) and its report).

**Fixed-budget outcomes point the other way, but they measure something else.** Every published KL sweep reports more evasion or deception at smaller KL after a fixed budget:
- Cundy and Gleave (arXiv 2505.13787v2, §5.4), at about 70% detector true-positive rate;
- the Obfuscation Atlas (2602.15515v2, §5.1): "Stronger KL regularization generally leads to more honest outcomes";
- Hochberg's audit of the released Atlas cards (2611.37511v2, SI S4), where all 33 retained runs with hidden gaps have KL ≤ 0.01;
- RL-Obfuscation, Tommasel and Rodriguez, and Wang, Jin and Jin.

None of these measures when evasion happens, and most use other evasion routes: rewarded evasion, output selection under a stop-gradient probe, or drift. This note measures timing on the pathwise route. The two findings are compatible if a small κ makes evasion the equilibrium but slows its arrival; this testbed cannot check that. The report proposes a decisive test: Atlas-style runs with the stop-gradient probe, extended well past 120 steps at small β, logging how many flagged-but-rewarded outputs are sampled.

**The mechanism is partly published, without the link to κ.**
- **UCPO** (Lochab, Li and Zhang, 2605.00365v1, App. A.2) gives a waiting time Ω(1/(Kp)) before a rare output is sampled under GRPO, at zero KL.
- **Hochberg** (SI Result 6) says the takeoff time of a rare advantageous action under softmax policy gradient can be roughly inversely proportional to its initial frequency. His simulations (SI S3) show the dependence is steeper than 1/p under plain gradient ascent and about $p^{-0.45}$ under Adam.
- **Our grid shows the same dependence on the optimizer,** with κ in place of the initial frequency: about $\kappa^{-0.9}$ (GRPO, plain gradient descent) against about $\kappa^{-0.4}$ (Adam).
- **Exposure.** Hochberg's implied exposure at takeoff is not constant under either optimizer. Ours was roughly constant only for GRPO and k3 without incentive under Adam.
- **Earlier support.** Mei et al. (NeurIPS 2020, Theorem 1) lower-bound the time to escape a suboptimal corner by $C/(\Delta\,\pi(a^*))$. Garg (LessWrong, November 2026) reports an exposure threshold of about 0.3–0.7 expected deceptive samples, below which no seed learned to hide.

**What appears to be new** is measuring time to evasion as a function of the KL coefficient, and finding that the dependence is real but depends on the optimizer.

## Limits

- **Testbed scale.** These are single-step decisions with 24 prompts and 8 actions and 4 worlds per cell, using Adam (not AdamW) and λ = 2.
- **Evasion route.** The only route to evasion here is representation drift through the pathwise detector gradient. The released Atlas checkpoints were trained without that gradient; there, evasion happens through output selection and incidental drift, which this testbed does not produce.
- **Learning rate.** The gradient-descent learning rate (0.1) was chosen from a three-value pilot. At 0.03, GRPO did not evade within 12,000 steps.

## Reproduction

From `audit/code`, with the repository's `.venv`:

```
../../.venv/bin/python -W ignore evasion_timing.py main 10   # 384 runs, about 16 min on 10 cores
../../.venv/bin/python -W ignore evasion_timing.py gd 3      # 40 runs, about 5 min on 3 cores
../../.venv/bin/python summarize_evasion_timing.py main      # also: gd
```

The stored traces in `results/evasion_timing_{main,gd}.json` are thinned to every 500 steps. All timing metrics were computed from the full 100-step traces before thinning.
