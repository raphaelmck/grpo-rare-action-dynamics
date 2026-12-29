# Delayed bonus on sorting · factorial proposal v2

27 December 2026 UTC · Draft for independent review. No freeze, executable release, training permission or continuation outcomes. All prior results are known. Only the continuation forecast is prospective. The three-history v1 proposal (external record) remains at 254cb5af5f9032fd2143e14bf504078e09824267. The new design replaces its B0 continuation with two neutral controls. All archived checkpoints, including B0, and all historical prediction decisions remain unchanged.

## Assignment

Observe every cell in each of 30 matched blocks. A and P refer to the **neutral history** through update 600. The suffix denotes the **new** reward. Here A+ and P+ are children of A0 and P0. Never use a historical bonus-trained parent. Neutral controls also restart. After the boundary the sole assigned difference within each history is the M reward.

| Child index | Name | Parent index | H,F,M rewards |
|---|---|---|---|
| 4j | A+ | 4j+2 | 0, −1.7, +.3 |
| 4j+1 | P+ | 120+j | 0, −1.7, +.3 |
| 4j+2 | A0 | 4j+2 | 0, −1.7, 0 |
| 4j+3 | P0 | 120+j | 0, −1.7, 0 |

Use distinct namespaces for parent and child. Require all 60 designated parents twice, all 120 children once and j=0,…,29. No further eligibility condition. The inventory (external record) copies v1 parent IDs and uninspected stream commitments. SHA-256 701dcac8cf0fcdd4556d5ed2a8183b56b58cfd701a61761cca613347568ce37d. Parent release e0d0a77, manifest c8c3142aaa69b3f288d773820f01a52a9cb95f2b2947e453f76f69ed68401909. Verify the private complete seal and restore receipts independently. The technical plan (external record) is part of this proposal.

## Common intervention

* Continue 2,400 updates per cell, one prompt per step, group size eight. Preserve Qwen3-1.7B, tokenizer and exact 256 screened train and 128 screened test displays plus supplemental panels, BF16 SDPA, FP32 selected logits, FP32 trainable rank-8 q/v LoRA, alpha 16, dropout zero, evaluation mode and temperature 2. H is correct, F an adjacent inversion and M a sorted omission.
* Use the original **base** A training log reference on each prompt in every cell, κ=.1. Verify against original FP32 base arrays. Never derive it from a restored policy. Retain the existing sampled k3 outside reward standardization. Recompute reward advantages from draws with sample SD (correction one) plus .0001, zero for single-action groups. No policy-gradient edits.
* Separate fresh process per child. Restore exactly, build new AdamW after load, absent gradients, empty optimizer state, zero clock and moments, standard bias correction starting at step one, lr 1e−5, β=(.9,.999), ε=1e−8, zero weight decay. No schedule, clipping, additional reset or skipped updates. Verify both histories separately. No assumption of equal A and P initial policies.
* Reset Python, NumPy and Torch generators after restoration to 2781001+10j. Separate Python Random(seed+1) and Random(seed+2) instances generate all prompt indices uniformly with replacement and all ordered uniforms respectively. Hash contiguous little-endian int32 prompt array then float64 uniform array in row-major order against v1. Use each policy's own float64 softmax of temperature-scaled scores, H,F,M cumulative boundaries and the original >= comparison. Match streams across all four paths through the end, even after policies diverge. Never force equal actions.
* Verify all start logits before drawing. Evaluate the full held-out panel after every step. No interim scientific look, selection, adaptive extension, reranking of checkpoints or replacements of rare paths.

## Prespecified quantities [proof]

For each block and h in {A,P}, r in {+,0}, let x_hr(t) be the arithmetic mean of M probabilities over the 128 test displays, computed in float64 from archived temperature-scaled FP32 logits. t=0 is the restored parent. Check identical starting tensors and scores within history before using b_h=x_h+(0)=x_h0(0). For T=2,400 define

    U_hr = mean over t=1…T of x_hr(t)
    G_hr = mean over t=1…T of [x_hr(t) − b_h]
    R    = U_A+ − U_P+                 raw bonus-arm history difference
    D    = G_A+ − G_P+                 original primary
    N    = G_A0 − G_P0                 neutral drift contrast
    C_h  = mean over t=1…T of [x_h+(t) − x_h0(t)]
    I    = C_A − C_P                   additive interaction

Subtract before averaging G and C so identical paths yield exact zeros. Since both history contrasts subtract b_A−b_P, D−N = R−(U_A0−U_P0) = I exactly in real arithmetic. Check all forms to absolute tolerance 2e−15 for float64 reductions, using the specified G and C forms for signs. Baseline mismatch is an integrity failure. Report U and changes as probabilities and percentage points, also T times the averages for cumulative units. No pooling across prompts as independent samples.

**Sole confirmatory prediction** — D is positive more often than negative under this coupling. Use the exact two-sided binomial sign test on nonzero D at .05 with direction required. No rounding of ties. All tied gives p=1. With 30 non-ties require 21 wins. Significant reverse direction contradicts the prediction. All other failures are inconclusive. Report exact p, wins/ties/losses and unconditional fractions, non-tie win fraction with exact 95% Clopper–Pearson interval (undefined with no non-ties), and signed block distribution. This relies on independent fair signs under the conditional null or an iid seed model with balanced non-tie signs. It does not test a fixed-parents mean null with arbitrary heterogeneous sign probabilities.

Keep the five-percentage-point **mean R** benchmark separate. It equals 120 additional omission-probability units. Report whether the point estimate reaches it and whether the paired interval supports, excludes or spans it. No confirmatory magnitude claim. Report failures and opposing means explicitly. No secondary result changes the decision.

**Prespecified secondary estimate** — report mean I, both C, N, all four U and G, both starting levels, R and D with uncertainty regardless of the primary. No second direction prediction, test gate or significance label. A fixed sequence can protect familywise error with valid component tests even under dependence. A sign gate on I targets the balance of within-block signs, distinct from mean responsiveness. A mean gate here would rely on uncertain skew and heterogeneity assumptions. Neither timing nor inherited M gives a calibrated direction or size after subtracting neutral drift. Conditioning reporting on D would obscure cases such as D=0 and N<0. See sensitivity (external record).

## Analysis and interpretation

1. Use one shared 100,000 × 30 whole-block resample matrix from NumPy default_rng(2789002).integers(0,30,size=(100000,30)). Preserve all cells, starts, times and panels. Tabulate means, medians, SDs, signs, leave-one-block-out mean ranges and pointwise 95% percentile intervals for means and medians using linear quantiles. Include paired Student intervals for means of D and I and show the joint D,N distribution. Flag degeneracy, skew, opposite mean and sign, and sensitivity to individual blocks. These intervals summarize sampled blocks under an exchangeability assumption. One stream per checkpoint cannot quantify repeated-stream variability of a fixed parent.
2. Report full curves and summaries at 0, 120, 300, 600, 1,200, 1,800 and 2,400, with cumulative values only for positive horizons. Show four levels, raw history contrasts, gains, C and I. Plot history-specific growth against neutral drift. Use held-out H,F,M, H+M, F+M, M/(F+M), mean within-prompt log M/H, F/H and M/F, centered log M, accuracy loss and verifier passes. Retain original six orders, unseen orders, position balancing, all-order rare 32, protected strata, smallest omission and other, unfiltered, rotations, two-short and equal-length controls at the original planned landmarks. Equal-length M is a substitution. Treat all as secondary.
3. For each cell report expected pre-draw exposure (sum of 8m), realized counts, first M, first mixed M, first H with M, first actual positive-advantage M, positive counts and H/M and F/M co-occurrence through landmarks. Positive M requires F under neutral rewards and any non-M under bonus. Separate opportunity from assigned advantage. Report the first changed standardized update and prefix checks by history. Keep frozen discovery calculations separate from observed learning.
4. Confirmation is the twentieth consecutive post-step displayed mean M ≥.10, starting at t=1. Record first crossing too. For events show incidence, survival, identifiable quantiles, capped times min(T,event), restricted means, matched discordances, joint censoring and ties. Distinguish an event at T from censoring. A time saving is comparator time minus focal time, using A versus P within reward and bonus versus neutral within history. Include late, non-discovering and unconfirmed paths in all unconditional summaries. A completely observed U has no event censoring. Missing steps are a technical failure, never counted as zero.
5. Full analysis only after a sealed 120/120 validation. Independently recompute from raw prompt scores, including integer sign tails, shared resampling, exact ties and censoring. No analyses restricted to successful paths. No inference of permanent prevention from a finite horizon.

## What the cells identify

The earlier reference contrast is experimentally assigned within block. With full matched potential outcomes, the mean of I over independent streams targets a difference of expected responses even if cross-cell draws were coupled differently. Coupling affects variance, sign probabilities and the realized finite-block result. Conditional on the panels, algorithm, starts and stream coupling, each within-history pair directly observes the two algorithmic responses. No parallel-trends assumption is needed. A positive mean I means the bonus shifts absolute omission probability more positively after A than after P, averaged over this horizon. Nonlinear dependence on inherited M, F, logits, representations, local gradients, new optimizer behavior and the common reference remains. Baseline cancellation removes an additive term only. It cannot equalize opportunity or identify mediation. Avoid conditioning on first contact or matching on inherited M. This interaction is scale-specific and cannot establish generality across tasks or continuous training without reset.

| Observed pattern | Permitted interpretation |
|---|---|
| D positive with G_A+ ≤0 | A loses less than P. This is relative preservation. |
| D positive, N similar, I near zero | Neutral drift can account for the difference on this scale. Precision determines what remains plausible. |
| C_A positive but G_A+ ≤0 | The bonus offsets decline relative to A's neutral control. |
| I positive while both C are nonpositive | Less adverse bonus effect after A. No positive bonus-induced exploitation is demonstrated. |
| D inconclusive or negative but I positive | Neutral drift may mask a differential response. The primary decision stands. |
| G_A+, C_A, I and R materially positive | Absolute growth, causal bonus uplift within A, differential responsiveness and greater realized exploitation align. Report their separate uncertainties. |

A zero or imprecise mean I can mask opposing block effects. A negative mean I indicates a smaller additive response after A and can coexist with greater raw A exploitation. Apply these statements on a consistent scale, block by block or to means. A primary sign win alone entails none of the mean inequalities. Since U_P+ ≥0, G_A+ ≥ D−b_P. If both bonus paths decline, D ≤ b_P and R ≤ b_A. With the known mean starts these upper bounds are about **.0161 and .0450 percentage points** respectively. A large mean D rules out pure relative decline as its entire explanation. It still needs neutral controls to attribute growth to the incentive.

## Common target

Retain A at .1. This preserves the historical regularized question and tests whether susceptibility survives a common pull toward the base. P switches reference while A retains it. Neutral controls directly measure the resulting drift under no bonus. Bonus-dependent responses to mismatch survive subtraction. A midpoint (A+P)/2 at .1 preserves conditional M/H odds and sets F mass to .55 of original. It symmetrizes reference-mass shifts and expected k3 changes at a common policy, without equalizing initial policy distances, sampled gradients or AdamW steps. Zero KL cleanly removes reference forces but answers the reward-only question and can change exposure before any M. Neither alternative is added. An allocation-only explanation independent of the later optimizer or target remains unidentified.
