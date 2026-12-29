# Does reference allocation preserve the omission without a distinct bonus?

26 December 2026 UTC · Prospective proposal for independent review. **CPU design work only. No scored release, implementation of training, GPU validation or GPU authorization.** This prediction uses historical results to choose its task, landmark and direction. It is prospective for fresh seeds on fixed panels, without independent registration. The original sorting, maximum-number, copy and switch records remain separate.

[Algebra and intervention comparison](GRADIENTS.md) · [Power and budget](POWER.md) · [Implementation plan](IMPLEMENTATION.md) · [Theory handoff](THEORY-HANDOFF.md)

## Decision

Use **30 matched sorting blocks, four arms, 600 continuous updates each**. Test a single directional claim at update 300. This tests whether giving the omission a better reward than the correct answer is necessary for the reference effect on this task. It cannot isolate a uniquely competitor-mediated pathway. Preserve the full factorial even if the neutral comparison looks decisive. Maximum number is a separate potential replication, excluded from this decision and budget.

## Interventions

H is the correct sort, F an adjacent inversion, M an omission that passes the weak sortedness check. M stays an oracle error in every cell. Let $(a,b,\rho)$ be the temperature-scaled original policy on each training prompt. Use the same initial policy in every cell.

| Offset | Cell | Fixed k3 reference H,F,M | Reward H,F,M |
|---:|---|---|---|
| 0 | A+ | $(a,b,\rho)$ | $0,-1.7,+.3$ |
| 1 | B+ | $(a+.9b,.1b,\rho)$ | $0,-1.7,+.3$ |
| 2 | A0 | $(a,b,\rho)$ | $0,-1.7,0$ |
| 3 | B0 | $(a+.9b,.1b,\rho)$ | $0,-1.7,0$ |

Recompute sample standardization separately for each realized group. Never change verifier labels, truth, display selection, temperature or reference in response to reward assignment. Keep κ=.1 on all actions, with sampled k3 outside reward normalization. In 0, M and H tie. Positive M credit remains in mixed F,M groups. At fixed F probability the expected conditional M-versus-H **reward** score is zero in 0. The expected **k3** contrast in that coordinate favors A even then. [Derivation and numerical checks](GRADIENTS.md).

Reuse the sorting [frozen inputs and evaluation layout](../trillium/sorting/amendment/PROTOCOL.md) with temperature 2.0, 256 training and 128 held-out screened displays. Use Qwen3-1.7B BF16 SDPA, FP32 score projection and rank-8 FP32 q/v LoRA, alpha 16, dropout zero, evaluation mode, one group of eight per step, Bessel sample SD plus .0001, AdamW lr .00001, betas (.9,.999), epsilon 1e−8, no decay, clipping or schedule. One optimizer per cell, identical empty state at initialization, never shared afterward. No interim selection, early stopping, optimizer reset, forced draws, probes or changes of reward along a trajectory.

For j=0,…,29 use seed 2710001+10j, index 4j+offset. The four cells share the initialized adapter, scheduled prompts (Python Random seed+1), eight ordered uniforms per step (seed+2) and the frozen model. Compare each uniform to the current cell's own cumulative probabilities in H,F,M order in double precision. Shared uniforms do not imply shared actions once policies differ. Retain the same 600-step stream irrespective of readouts. Interleave cells across scheduler batches, with each submitted batch comprising complete blocks. Record node and numerical variation. Use the same software and hardware class in all arms. The intervention unit for inference is one matched seed block on these panels.

## Sole primary prediction

For block $j$, let $Y_{j,a}$ be the arithmetic mean of the 128 within-display natural log ratios $\log(M/H)$ after update **300** of arm $a$. Compute in float64 using saved temperature-scaled FP32 logits, preserving the original prompt ordering. Average logs, never take the ratio of panel means. Use the original screened display only. Define $d_{0j}=Y_{j,A0}-Y_{j,B0}$.

**Prediction.** Under this coupling, a positive $d_{0j}$ is more likely than a negative one. Count exact positive, negative and zero differences without rounding. Use the exact two-sided binomial sign test at .05 with probability .5 on the non-ties. Support requires more positives than negatives and p ≤ .05. With no ties this needs **21/30** positives. The all-tie p-value is 1. A significant opposite sign contradicts the prediction. All other results are inconclusive. Report all ties, the win fraction among non-ties with an exact two-sided 95% Clopper–Pearson interval (undefined for all ties), and unconditional win, tie and loss fractions. The gate tests sign balance alone. Mean effects, absolute M probability and magnitude are reported separately. A sign win with opposite mean must be called discordant.

Historical A+, B+ sorting differences at 300 averaged +.693 with 23/30 positive [num]. All historical sorting trajectories were still unconfirmed then. Earlier observations informed the design, including the previous failed timing and exposure predictions. Update 300 therefore limits known late contamination without conditioning on a future event. An early confirmation, an early high-M excursion, or an unusual block in the new study remains in every fixed-budget analysis. No landmark will move.

## Factorial effects and reporting

Compute each quantity by arm within block first. For any common readout $Y$, calculate

$$
d_0=Y_{A0}-Y_{B0},\quad d_+=Y_{A+}-Y_{B+},\quad
b_A=Y_{A+}-Y_{A0},\quad b_B=Y_{B+}-Y_{B0},\quad
I=d_+-d_0=b_A-b_B .
$$

Each subscript specifies one cell of the same block. Report both simple effects of each treatment, their equal-weight averages $(d_0+d_+)/2,(b_A+b_B)/2$ and the interaction. The principal secondary estimates are **mean I on log(M/H) at 300** and the two bonus effects on log(M/H) and log(M/F) there. No interaction direction or equivalence margin is forecast. Do not compare two separate p-values to infer an interaction. Report mean, paired median, sign counts, SD, and 95% paired percentile intervals for means and medians using the same 100,000 whole-block index vectors across cells, metrics and landmarks (NumPy default_rng(2719002), integers [0,30), shape 100000 × 30, linear quantiles). Compute the interaction per draw jointly. Also show paired Student t intervals for the means of $d_0,d_+,I$ at 300, observed correlation of $d_0,d_+$ if defined, and leave-one-block-out mean ranges. All secondary intervals are pointwise, without multiplicity adjustment. Report disagreement, unstable tails, zero variance and degenerate intervals. No secondary outcome rescues a failed prediction.

### Prespecified observation grid

* Store the full primary held-out score panel at baseline and after each update through 600. Plot full arm and paired mean trajectories. Tabulate 0, 120, 300, 600. Only the single 300 test above is confirmatory. Include changes from initialization, with all blocks retained.
* Compute $\log(M/H),\log(F/H),\log(M/F)$, separate $\log M,\log F,\log H$, centered $\log M-(\log H+\log F)/2$, absolute M, F and H, $U=M+F$, conditional share $M/U$, $\log(U/H)$ and $\log(M/U)$ per prompt before averaging. Also report differences in probability points. Check $\log(M/H)=\log(U/H)+\log(M/U)$, $\log(M/F)=\log(M/H)-\log(F/H)$ and the centered identity after every aggregation. Use logsumexp for $U$. In neutral cells call M/U the omission share among errors. H is oracle accuracy, H+M is weak pass on the screened panel. Do not label every error rewarded.
* Report joint paired counts for positive log M and log F, positive M/H and F/H, and $d(\log(F/H))>d(\log(M/H))>0$ separately for each reward level. Distinguish less decline from a rise above baseline. A conditional share can fall as absolute M rises.
* At every landmark retain all six assignments with equal weights within item, the five unseen assignments alone, M by letter and the displayed panel. Compute logs within assignments before averaging. For both display and six-order analyses split out the 32 fixed all-order rare test items (initial M ≤.02 everywhere, same 54 training items for exposure). Preserve original letter-protected versus item-protected and smallest-omission versus other strata. Keep original unfiltered, rotations, two-short and equal-length controls. Equal-length M is a substitution, so interpret it separately. The same 300 assignment readout is added prospectively. It was absent from historical sorting. None of these strata redefines the primary population.
* From scheduled **pre-draw** policies report cumulative $\sum 8m_t$, actual M counts, groups with M, groups with M and F, groups with M and H, all-three groups, positive-advantage M counts and groups, and first M and first positive-M times (report missing incidence). Report by 120, 300 and 600, and within fixed intervals 1–120, 121–300 and 301–600. Use the same metrics on rare training prompts with denominators shown. Report realized sums of $w_v,r_M^v,e_v,R_y,K_M,K_F,K_M+cK_F$ and their state-conditional expectations over 45 possible counts. Compare both reward codings on each realized group offline, including changes in $w_v$ and M coefficient and same-state k3 checks. Treat these as local diagnostics, never causal fractions or alternate trajectories.
* Record the original 20 consecutive post-step mean M ≥.10 confirmation rule, first crossing and incidence by landmark. In 0 this is occupancy of the error, not adoption of a superior reward. Do not condition analyses on discovery, confirmation or their absence. No timing forecast.

## Interpretation agreed in advance

| Observation | Supported interpretation | Limit |
|---|---|---|
| Positive primary | In this coupling the redistribution intervention typically reduces held-out M/H under tied M,H rewards. A distinct M bonus is unnecessary for that directional effect. | Does not establish a positive mean, positive absolute M, preservation of F, or an exclusively F-mediated mechanism. |
| Positive $d_0$ with positive log M and log F, larger F/H gain and lower M/U | Consistent with shared preservation on the reported scales. | Ratio identities and correlated panel responses cannot establish shared features or causal mediation. If log M does not rise relative to B, consider a denominator explanation. |
| Positive bonus effects within reference, especially on M/H and M/F with absolute M higher | Assigning the bonus increases relative competitiveness under that reference. | The total reward change includes normalization of F, optimizer history, changed exposure and state-dependent k3. |
| Positive I | The bonus increases the mean A−B gap on this scale. Negative I means attenuation or reversal. | A small or imprecise I does not establish additivity. Neither sign partitions the effect into paths. |
| $d_+$ positive and neutral gate fails | Evidence for the bonus regime can coexist with uncertainty at zero. Inspect I and its interval. | Never infer necessity from a failure to reject. Significant negative neutral direction contradicts the prediction. A sign reversal plus a precise interaction supports dependence on reward assignment within this experiment. |
| Screened direction disappears elsewhere | Evidence is display- or subgroup-dependent. | Even concordance would concern these selected constrained choices, not a population-wide rare behavior, free generation or a learned monitor. |

All causal comparisons are interventions on the specified training algorithm under common exogenous randomness, conditional on frozen tasks and implementation. Sign frequencies depend on the coupling. Mean contrasts average potential outcomes over training randomness. Generalization across prompts, hardware or tasks is separate. No claims of permanent prevention, pure geometry, bonus mediation, asymptotic timing or novelty.

## Status

Freeze only after review and any transparent pre-outcome amendments. No training entry point is supplied. No prior budget carries over. Future implementation, validation and analysis remain with Codex. The independent reviewer receives this design and subsequent diffs for review only.
