# Next experiment · Where does a rewarded miss go?

Implementation handoff · 2026-12-21 · Retrospective design after both anchor studies. No changes to either protocol or [the frozen shared-gradient tests](SHARED_PREDICTIONS.md). The two additional exploratory scores are [separately timestamped](CONVERSION_PREDICTIONS.md). They reuse these states and do not change the frozen gates. [Estimands and proofs](CONVERSION.md) · [Known results](EVIDENCE.md)

**Primary diagnostic.** At the same pre-update state, measure how much an actual one-step rewarded-miss update moves (i) its source prompt, (ii) other training prompts and (iii) the screened evaluation panel. Keep absolute changes alongside the frozen ratios. Then integrate over natural group compositions. This separates small gradients at the source, poor transfer, optimizer response and a different mix of opportunities. Never substitute a reference-change probe for a miss-reward probe.

## 1. States and priority order

1. **Run first.** Use the first 20 fresh matched blocks across maximum-number and original copy with full original-reference k3 (A). Pair adapter seed and prompt-index/draw random streams across tasks, preserve each task's own frozen inputs. Use the scheduled training prompt i **before** sampling updates 200, 400, 600. Score all three tests in SHARED_PREDICTIONS.md exactly there. This is 120 states. Save replayable snapshots or perform forks in place. Carry all seeds, including early successes. Do not condition on discovery. First do one unscored dry run and verify exact restoration and directional derivatives.
2. **Matched control.** Add B at the same three updates with the same within-task initialization, index and draw stream. B has reference (h₀+.9f₀,.1f₀,m₀), κ=.1. It follows its own policy and moments throughout. Distinguish an A-versus-B *trajectory* comparison from a one-step A/B fork at a common state. The original ratio tests use A states only. No need for C or D to discriminate the four mechanisms.
3. **To estimate totals through 600.** Before training draw one independent uniform integer in each of six strata [1,100], …, [501,600] for each block, shared across its tasks and arms. Suggested reproducible generation is NumPy default_rng(260121), draw a (20,6) matrix of integers in [1,101), add 100 times the zero-based column. Record this matrix before trajectories. Do the natural-group measurements in §4 at the chosen steps, on the scheduled prompt. If a step coincides with a fixed checkpoint, compute once but keep both analysis roles. Multiply each estimate by 100 and sum by seed. This is unbiased over the independent time selection conditional on each realized trajectory if probes do not affect training. Fixed 200/400/600 alone estimate only landmark contrasts. Keep ordinary E and the group statistics in §4 at **every** parent step using logged probabilities. For later conversion, repeat with one independently chosen step per 100-update stratum through 2400, if budget permits, with separate totals for 601–1200 and 1201–2400. Retain post-event paths and separate descriptive pre-event summaries. Do not interpret late exposure as a baseline predictor.
4. **When compute is scarce.** Preserve step 1, the local/other-training/evaluation measurements and exact parent checks first. At randomized steps compute the full 45-state first-order optimizer expectation, then use the stratified exact forward option below. State which parts were run. A first-order estimate alone leaves the forward residual unidentified.

For both tasks use unchanged rank-8 q/v adapters, no dropout, learning rate 10⁻⁵, AdamW (.9,.999), offset 10⁻⁸ and zero weight decay, a single group of eight, sample SD + .0001, detached standardized advantages and external sampled k3. Use temperature 2.5 and fixed role shifts throughout on number, temperature 3 without shifts on copy. Always map letters to roles H,F,M before forming contrasts. The 128 screened evaluation prompts are primary. The 384 extra copy targets are optional separate readouts. Never pool panels.

## 2. Measurement objects

At each snapshot form x=log(f/h) and y=log(m/h) **by subtracting adjusted logits**, after all shifts and temperature. Work in trainable parameter coordinates. Use a_i=∇x_i, b_i=∇y_i. For each branch save post-minus-pre changes and paired differences for

* **local** prompt i,
* **other train** mean over the remaining 255 (exclude i),
* **held out** mean over the 128 screened prompts.

Use uniform mean of prompt log ratios, not a log ratio of means. In parallel record mean m, its derivative ∇m=m[(1−m)b−fa], and breakdown by whether the miss letter matches that of i. Save the three letter-specific evaluation means of m for the stricter endpoint. For expected first-order calculations the panel gradients can be accumulated over batches once per snapshot. Use per-prompt coefficients before averaging ∇m. Do not use a derivative of mean y as the derivative of mean m.

For each readout L save its gradient l, or reproducible inner products and a replayable snapshot. For P=I and P=P_* (below) report

* a_iᵀPa_i, a_iᵀPb_i, b_iᵀPb_i, lᵀPa_i and lᵀPb_i,
* λ̂=a_iᵀPb_i/(a_iᵀPa_i), e_i=b_i−λ̂a_i, **local** e_iᵀPe_i and **absolute transfer** lᵀPe_i,
* if feasible on a fixed target subsample, the signed distribution of b_jᵀPe_i and a_jᵀPe_i. Negative and positive responses can cancel in the mean. The latter detects failure of the common competitor direction.

These quantities are gradient products with units. Keep them unscaled for frozen R. For actual contributions multiply by the correct step, bias coefficient and group weights. At zero projection norm flag R as failed per the frozen rule. For the remaining estimands keep full unprojected products.

## 3. Common-state forks

Save parameters, optimizer first/second moments, step counters, learning-rate and scaling state, RNG states, model mode, reference, adjusted logits, scheduled prompt and role map. Restore before **every** branch, including the parent. Use exactly one update per fork, full step and the same optimizer clock. Do not reuse altered moments. The parent consumes exactly its original group and RNG stream.

| Fork 1 minus fork 0 | Reference and counts (H,F,M) | What it identifies |
|---|---|---|
| Q | Parent reference, (7,0,1) minus (8,0,0) | Single-miss substitution including KL and optimizer effects |
| Pure miss-reward contrast | Same (7,0,1) and reference, full minus dropping only the miss reward **contrast coefficient** below | Conditional reward effect at identical samples and KL |
| Reference | (7,1,0) in both, s=1 minus s=.1 at κ=.1 | Original competitor-reference intervention, including the honest-reference change |
| Flag reward | Parent reference, (7,1,0) full minus flag reward coefficient removed | Suppression at identical draws, separate from KL |
| Composition | Parent reference, (6,1,1) full minus miss reward coefficient removed | Dilution and interference in a mixed group |
| Carryover | Zero input gradient versus no step | Motion due to stored moments and any decay. Use an explicit zero gradient, not grad=None |

For the reference fork compute the signed input coefficients of both contrasts before any optimizer processing. At b₀=initial flag probability the gradient difference is .9κb₀/8 times [(1/f+7/h)a_i−(1/f−7/h)(f a_i+m b_i)]. Report both coefficients, their norm, projected panel response and the unscaled geometry in §2. This avoids assigning a difference in b₀/f to a smaller Jacobian. Omission of sampled F KL instead gives κ(b₀/f−1)∇log p_F/8. Omission is optional and labeled separately.

**Frozen scores.** On A at the fixed landmarks compute R as the pooled held-out y product lᵀP_*e_i divided by pooled e_iᵀP_*e_i. Repeat raw with I as diagnostic only. Compute Q as the pooled held-out y difference for the Q fork divided by its pooled local y difference. Retain both numerators, both denominators and the other-training analogues. Score R_max>0 and R_copy<.70 R_max, and positive local Q differences, Q_max>0 and Q_copy<.80 Q_max, following the original denominator and missingness rules. For the maximum-number reference test the pooled fixed term must be positive and mean(|current adaptive|+|momentum adaptive|)>mean(|residual|), with panel averaging before absolute values. Report both current subterms before summing them. These tests remain prospective for the specified fresh blocks. The historical ratio .820 or .908 is neither R nor Q.

## 4. Natural groups and effective reinforcement

At the parent state enumerate the 45 triples n with sum 8. Weight by w(n)=8!∏p_l^{n_l}/n_l! on the scheduled prompt, using the policy, never the reference. Let r_l=n_l A_l/8 with detached advantages recomputed separately for each count triple, zero for constant groups. Let d_l=(n_l/8)κ(q_l/p_l−1), k_l=d_l−p_lΣd. Form

    g(n) = (r_F+k_F) a_i + (r_M+k_M) b_i
    g_minus_M(n) = g(n) − r_M b_i
    g_minus_F(n) = g(n) − r_F a_i

This is a **contrast intervention** relative to H. Do not mask a sampled score term, recompute standardization after removal or divide by the number of retained draws. At mixed groups the flag coefficient can itself depend on the miss. The minus-M branch preserves that dependence. The Q fork is an alternative substitution estimand. A further exact diagnostic compares n with n'=(n_H+n_M,n_F,0), recomputing all weights at n'. This replacement captures flag dilution and sampling-related KL changes too.

For any readout, let L(g) denote the exact post-step value at the common state, and Δ_M(n)=L(g(n))−L(g_minus_M(n)). Compute per snapshot

* Ordinary draws 8m, probability of a mixed group containing M, π=1−(1−m)^8−m^8, and probability of exactly one M with seven H, 8mh^7. Use stable arithmetic for π, or sum count probabilities.
* Expected standardized reward input W=Σw r_M=mβ(p), plus W/(8m), w-weighted counts of M with F, M multiplicity, negative flag input and separate KL coordinates. Record mass by miss letter, scheduled prompt and time stratum. These need no parameter gradients.
* **Effective miss reinforcement** I_L=Σw Δ_M(n)=π E[Δ_M | mixed M]. Report I_L, I_L/π, I_L/(8m), and the comparable replacement contrast. Sum **products**, not a product of means over states. A zero probability gives zero total and undefined conditional value.
* **Remaining drift** B_L=Σw[L(g_minus_M(n))−L(pre)]. Then I_L+B_L equals the conditional expected parent progress. For an additive attribution with no overlap, evaluate in this fixed order from pre-step to explicit zero input, KL-only, KL plus flag, full. Take adjacent differences. The flag-only deletion at the full state is a separate diagnostic and must not be added again. If order sensitivity matters, also report the reverse reward order.
* Use the same quantities for local, other train, held-out y and held-out mean m. For each panel separately accumulate expected progress, observed progress and their difference. If not evaluating every step, the latter contains time-subsampling error as well as on-policy noise.

**Practical evaluation.** With two source gradients, stream the 45 parameter gradients and Adam displacements in chunks, then project onto each l. No transformer backward per count is needed in the smooth model. Validate the reconstruction against direct training backward on the actual group and the fixed probes. For exact forwards on mixed groups there are 35 triples with 1≤n_M≤7. Cache equal branches. If full enumeration is too expensive, evaluate the (7,0,1) and (6,1,1) pairs exactly. Sample four further mixed triples with replacement proportional to w on the remaining set from a separate recorded RNG. Multiply their mean contrast by that set's probability and add the two exact contributions. If remaining probability is zero skip that stratum. For total parent drift use the exact realized parent step as one unbiased draw, or use the same mixed strata plus all no-miss and all-M groups. A lower variance option is to enumerate all first-order terms and sample only the exact-forward residual this way. Keep the sampling variance and label estimates. Never renormalize retained mass to one without restoring its factor.

## 5. Geometry, history, adaptive denominators and precision

Direction convention is ascent. Negate stored first moments if the optimizer implements loss descent. For the upcoming step t define H=β₁m_prev/(1−β₁ᵗ), q_t=(1−β₁)/(1−β₁ᵗ), P(g)=diag[1/(sqrt((β₂v_prev+(1−β₂)g²)/(1−β₂ᵗ))+ε)], P_*=P(0). With common base and Δ=branch 1 minus 0, report the four projected terms below and the actual difference minus their sum.

    fixed       = η q_t lᵀ P_* Δg
    current_1   = η q_t lᵀ (mean(P) − P_*) Δg
    current_2   = η q_t lᵀ ΔP mean(g)
    momentum    = η lᵀ ΔP H

Use arithmetic means across branches. Compare against the unsplit step projected directly. Raw products at P=I have no implicit learning rate. A nonzero ΔP H is history acting through the denominator. Check with frozen denominators and a separate zeroed historical numerator at sentinel snapshots. The common momentum step by itself cancels from the linear difference. Use the same clock even for a zeroed history diagnostic.

* Preserve production BF16 backbone, FP32 adapters and optimizer for the scored forward forks. Record dtype, loss scaling, clipping, batch layout and token order. Keep the panel batch layout identical across paired forwards. For continuity with prior raw probes use chunks of four for backward, normalize once by exact panel size. Repeat selected probes at a second chunk size.
* Form probabilities, count weights, reference ratios, reconstructed contrast coefficients and diagnostic reductions in FP64. Cast **both** factors before products and sum with FP64 accumulation, including across tensors. Retain real optimizer rounding for the scored update, and compute an FP64 shadow decomposition from saved inputs. Log the norm and panel projection of actual minus shadow displacement. Compare original vs reconstructed gradients in relative L2 and projected terms, plus absolute errors near zero. A BF16 backward need not be exactly linear under recombination. If discrepancies are material, use direct backward for sampled count pairs and report the reconstruction gap. A direct-gradient minus-M control can differentiate the same loss plus r_M y_i with r_M detached in descent convention.
* Require bitwise parent restoration, identical scheduled prompt/uniforms, finite inputs and nonnegative second moments. Check count probabilities sum to one within 10⁻¹² and FP64 split against unsplit within 10⁻¹⁰ times max(1, sum of absolute terms), with a separate stable direct dot product. Report rather than silently discard precision failures. At each task's first dry-run landmark test identical-branch replay, direct versus reconstructed gradients, FP32 backbone derivative control if feasible and half/quarter step residual scaling. An unresolved BF16 residual combines curvature and numerical implementation. Do not call it curvature alone.

## 6. Analysis, inference and output contract

At each fixed landmark retain all 20 blocks. Pool by equal weighting over panel prompts, then three checkpoints within block, then blocks. Frozen ratios are **ratios of pooled quantities**. Also report absolute terms, medians, paired differences, signs, leave-one-block-out ranges, and time profiles. Bootstrap 100,000 entire paired blocks with a recorded RNG seed, retaining all tasks, arms, landmarks and randomized strata together. Keep signed denominators and count negative and zero draws. Undefined ratios stay undefined. Show a joint numerator/denominator plot or table. If a denominator interval spans zero, report the ratio as unstable and provide the numerator and denominator intervals. Do not change frozen point-score rules or impose a positive floor. Use linear score margins only with the stipulated denominator signs. Do not use prompt count as the inferential sample size.

For natural totals, at each matched scheduled step compute effective per-draw response S=I_L/(8m) if m>0. The exact paired identity ΔI_L=mean(S) Δ(8m)+mean(8m) ΔS uses the arithmetic mean across A and B. Report the two signed terms and their sum, then add the separately measured ΔB_L. Use direct differences when division is unstable. These arm-specific histories do not identify a mediation fraction.

Compare integrated local effect, other-training and held-out effects, residual drift and total drift on each arm's own path. Divide pooled totals by pooled draws only as an additional per-draw statistic. Show the same comparisons for early strata and common compositions, especially (7,0,1). Contrast within-task A−B and within-arm task differences separately. A single scalar ratio cannot distinguish the following.

| Observed pattern, checking both absolute and signed terms | Interpretation to investigate |
|---|---|
| Smaller local W-adjusted reward effect already for P=I, similar transfer ratios | Local geometry or temperature scale |
| Local comparable, other train weak or negative | Training prompts interfere or fail to share |
| Local and other train comparable, held out weaker | Evaluation transfer or panel selection |
| Raw comparable, P_* weaker | Historical coordinate scaling |
| Fixed denominator comparable, current terms or ΔP H attenuate or flip | Current adaptive response or momentum interaction |
| Q comparable, weighted natural effect different | Timing, prompt mixture, standardized advantages or group composition |
| Competitor probe weak, rewarded-miss probe comparable | Different restoration input or competitor direction, not evidence of weak miss reinforcement |
| Similar effective y progress, different m or streaks | Probability weighting, competitor gaps, position concentration, later drift or variability |

Save one parent-state row per (task, block, arm, step, scheduled prompt), one branch row per (state, group, intervention, readout), and one aggregation row per (state, readout). Include references, probabilities, timestamps, role map, actual count vector, count weight, inclusion/sampling weight, all KL and reward coefficients, denominator signs, local and panel gradients or sufficient dot products, projections above, exact differences, remainders, control errors, event indicators and a link to the replay snapshot. Keep branch-level data to recompute alternative aggregations without resampling. Preserve parent full-budget outcomes even with zero confirmations.
