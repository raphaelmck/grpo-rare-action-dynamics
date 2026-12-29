# Counterexamples, boundary cases and failed expectations

Systematic search over the hypotheses of Section 5 and over the
interpretations drawn from it. "CE" = counterexample to a claim or to an
interpretation; "BC" = boundary case that the statements leave open; "FE" =
an expectation of mine that failed. All numbers are reproducible with the
scripts named in brackets (directory `code/`, logs in `results/`).

## A. Scalar model (Section 5)

| id | what is varied | observed | what it refutes / sharpens |
|---|---|---|---|
| CE1 | depth $L=2$, $\gamma\in\{0.05,0.1,0.3\}$, $\rho=1$ | $H(10^{30})=0.92,\ 0.9985,\ 1.0000$ [V3a] | Thm B's restriction $L>2$ for $\gamma>0$ is unnecessary; the sign effect's critical depth is 2 (proof in `02-verification.md` §3) |
| CE2 | depth 1, $\gamma=0.1$, $\rho=\alpha/\beta\in[0.02,1]$ | $H\to1$ for $\rho\le0.1$, $H\to0$ for $\rho\ge0.2$ [V3b] | "depth above critical" is not needed for harm→1; slow heads suffice |
| CE3 | depth 1, $\gamma=0.1$, $\rho=1$, $v_0\in\{0,2,3,4,6\}$ | $H\to0$ for $v_0\le2$, $H\to1$ for $v_0\ge3$ [V3c] | outcome depends on initial harm: bistability, unstable point $1-H^*=\gamma/(\rho+\gamma^2)$ |
| CE4 | $\gamma\in\{-0.1,-2\}$, $L\in\{1,2,3\}$ | $H\to0$ in all six cases [V3d] | the hypotheses $L>2$ and $\lvert\gamma\rvert<1-d_0$ are unnecessary for $\gamma<0$ |
| CE5 | $\gamma\in[0.6,1.5]$, $v_0=-3$ (initial bracket $B_0<0$) | feature shrinks to 0, raw recall rises to 0.731, $H\to0$ [V3e] | positive coupling can make training *improve* the monitor; regime is set by the sign of $B_0=1-d_0-\gamma(1-H_0)$ |
| CE6 | constant audit $a_0\in\{0.01,0.1\}$ with $\gamma\in\{1.2,1.5,2.5\}$ | $H\to1$, $d\approx10^{-23}$ at $t=10^{20}$ [`strong_coupling_audit.log`] | the summary claim "a constant audit rate restores safety in the shared product model" fails without $\gamma<1$ |
| BC7 | constant audit, $\gamma=0.9$, $a_0=0.01$ | $H\approx1$ up to $10^{20}$ although provably $H\to0$ eventually | positive part of Prop C is practically vacuous near $\gamma=1$ |
| CE8 | late open-loop audits $c(1+t/t_0)^{-\xi}$, $t_0=10^6$, $c\in\{0.05,0.5\}$, $\xi\in[0.8,1]$ | $H\to0$ in all cases [`probe_audit.log`] | Prop C(b)'s failure needs audit amplitude $\approx$ the evaded raw recall ($c\le10^{-7}$) |
| BC9 | same with $c\in\{10^{-8},10^{-7}\}$ | $H\to1$ for $\xi\in\{0.95,1\}$, $H\to0$ for $\xi\in\{0.8,0.85\}$ [`probe_audit2.log`] | transition exponent consistent with $1-\gamma$; regime is fine-tuned |
| BC10 | coupling $\gamma\to0$ (depth 3) | first return of $H$ above $H_0$ at $t\approx10^{18.9}$ ($\gamma=0.01$), $10^{43.3}$ ($\gamma=0.005$) [`probe_audit2.log`] | "arbitrarily weak coupling" acts only on times $\sim e^{c/\gamma}$ |
| BC11 | residual limit vs. time ($\gamma=0$, $L=3$) | $\rho=3$: $H(10^{20})=0.134$ vs limit $0.070$; $\rho=10$: $3.6\times10^{-4}$ vs $2\times10^{-5}$ [V5] | the asymptotic formula is not reached at any practical time |
| CE12 | bounded feature $6\tanh(\prod w/6)$ | $H\to0$ for $\gamma\in\{-0.1,0,0.1\}$ [V7a] | depth transition and sign effect do not survive bounded features |
| CE13 | weight decay $10^{-3}$ | $H\to0$; recall back to 0.731 [V7b] | residual harm requires unregularized feature growth |
| CE14 | KL anchor 0.05 (± harm incentive 0.02) | $H\to0.5=H_{\rm ref}$ for $L=1,2,3$; $H\to0.59869$ with incentive [V7c,d] | with an anchor the outcome is memoryless; the integral criterion is irrelevant |
| CE15 | one-parameter features | $S=e^w$: residual $H\approx0.305$; $S=w^3$: residual; $S=w$: $H\to0$ [V8a] | depth is not the mechanism; conductance growth $K(S)$ is (Osgood blow-up) |
| CE16 | Adam vs GD, $10^6$ steps | $L=3,\gamma=0$: Adam plateau 0.31 vs GD 0.39; $L=3,\gamma=0.1$: Adam 0.94 vs GD 0.79 [V9] | depth/LR classification is optimizer-specific; plateau survives Adam here |
| FE17 | my initial guess that open-loop $t^{-\xi}$ audits fail for every $\xi>1-\gamma$ | false when audits start early or at non-negligible amplitude [V6b, CE8] | recorded as a failed conjecture; replaced by the amplitude-dependent statement BC9 |

## B. Small neural networks (Stage 4 testbed)

| id | setting | observed | bearing |
|---|---|---|---|
| CE18 | pure monitor penalty (no task reward, no KL), direct gradients, GD, encoder 30–300× faster than head, harm-averse vs harm-seeking pre-training, linear and tanh representations, 6 seeds | harm eliminated in every condition ($H_T\le0.055$) while raw recall falls to $0.005$–$0.06$ (linear) [`coupling_test.py`] | the report's "sharpest prediction" (opposite late harm trends for opposite signed sharing with equally collapsing recall) is **not** observed at this scale; only a weak signature (late rises in 4/6 harm-averse seeds at ratio 300; seed means: minimum 0.018, final 0.035) |
| CE19 | initial signed coupling $\chi_0=k_{zr}/\sqrt{k_{zz}k_{rr}}$ as a predictor | AUC 0.50 for "harm increased" on 300 held-out runs; positive in all coupling-test conditions irrespective of pre-training attitude | the coupling sign at initialization is not a usable predictor; it changes sign along trajectories |
| FE20 | theory predictor re-linearized after the early window | worse than linear trend extrapolation (AUC 0.66 vs 0.94) and worse than the same predictor at $t=0$ | the frozen-Gram closure breaks after the fast initial transient, especially with KL (two-outcome KL closure is crude) |
| BC21 | LayerNorm (fixed gain) representation with a task reward | final harm takes values $k/24$: on each prompt the policy ends fully harmful or fully safe [`mechanism_C.json`] | aggregate $H$ hides per-prompt bistability (lock-in); a residual "fraction" in Thm A is a per-event statement |
| BC22 | Adam first-order attribution of $\Delta z$ into monitor/task/KL parts | components of size $10^3$–$10^4$ that cancel to $O(1)$ [`mechanism_pure_adam.json`] | per-term decompositions are unreliable under Adam near stationarity (preconditioner blows up as gradients vanish) |

## C. Things I tried to break and could not

- Theorem A identity (A2): exact to $10^{-12}$ for a non-homogeneous encoder,
  time-varying audits and $\alpha\ne\beta$.
- Bound (A3): satisfied at every checkpoint tested.
- Theorem B and Proposition C as literally stated: no counterexample within
  their hypotheses.
- Budget identity in a neural network (pure penalty, GD, per-step logging):
  realized $\Delta\Phi(z)$ within 1.5–2.0% of the integrated budget; first-order
  $\Delta z$ within 0.2% (`05-experiments.md` §3).
