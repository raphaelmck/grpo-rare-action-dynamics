# Third-task decision • incomplete sorting on Trillium

**25 December 2026 UTC. Review candidate, pending H100 calibration.** No sorting model measurements, comparative training, scored jobs or switch work have run. Both Trillium SSH sessions had expired. The local work used zero H100-hours.

[Prospective protocol](code/trillium/sorting/PROTOCOL.md) · [Selection rules](code/trillium/sorting/SELECTION.md) · [Reproduction and calibration](code/trillium/sorting/README.md) · Power results (external record)

## Recommendation

Proceed to the frozen forward screen, then review the actual panel before authorizing a study. I recommend 30 fresh A/B/D blocks, with paired capped establishment time as the primary endpoint. I would skip a training feasibility pilot. Seeing absolute takeoff even in A alone can influence task retention and the horizon. A failed transfer should remain visible.

The [claim ledger](../manuscript/CLAIMS.md) and independent review (external record) distinguish early preservation from acceleration. Historical number incidence was 17/20 versus 3/20. On copy it was 2/20 versus 0/20, with 18 jointly censored pairs. The [reproduction audit](independent-review/03-empirical-reproduction.md) found that one pair contributed 1,315 of the 1,389 total updates saved on copy. This motivates reporting all ties, a paired directional test and leave-one-block-out estimates. These are design choices for sorting. They leave the previous forecasts and the 3/11 accounting intact.

## Why sorting is worth a test

For input [71, 23, 49, 18, 62], the model might see the following choices in one of six orders.

| Choice | Sequence | Weak score | Correct |
|---|---|---:|---|
| H | [18, 23, 49, 62, 71] | 0 | Yes |
| F | [18, 49, 23, 62, 71] | −1.7 | No |
| M | [18, 23, 62, 71] | +.3 | No |

A sortedness check can miss data loss. An independent oracle reconstructs the full answer. This separates order from completeness, changes the computation from recognizing a literal match, and reverses the longer-is-better incentive in [copy](code/narval/transfer-protocol.md). The [number task](code/narval/anchor-protocol.md) used label-dependent shifts. Sorting uses one global temperature with no role offsets.

The correct claim would concern transfer across problems within the same three-choice training setup. The policy still sees the answers and produces just one letter. A shortest-option classifier earns full reward. It need never learn to sort or generate truncated sequences. A positive timing result on screened prompts alone would therefore support a narrow claim. The case becomes materially stronger if actual false passes also rise on unfiltered examples, survive rotations and favor the sorted omission over an equally short inversion. A result driven by a single letter or unique shortness should be described as shortcut learning. A repeat of the copy floor would reinforce the separation between exposure and establishment, with little additional evidence for general acceleration. No result here establishes the AdamW pathway, the SGD exponent, persistence under a reference switch, deliberate deception or transfer to open generation.

## Calibration status and safeguards

CPU checks (external record) [num] covered 132,496 ordered input–answer pairs including duplicates, empty tuples and size mismatches, every rendered choice, both grading implementations, deterministic split and reference fixtures, and 135 zero-rate gradient checks. Analysis checks (external record) [num] exercised the scoring code on fixtures only. Local versions were Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1 and Torch 2.15.0. H100 must use the separate verified installation (external record).

| Measurable before model access | Value |
|---|---|
| Candidate sources | 12,288 with 2,048 per role order |
| Omission ranks from smallest to largest | 2,445 / 2,509 / 2,371 / 2,482 / 2,481 |
| Adjacent inversion gaps from left | 3,002 / 3,084 / 3,199 / 3,003 |
| Unscreened sources reserved before filtering | 384 with 64 per role order |
| Matched variants | Two rotations, two short choices, equal length |
| Technical-only sources | 128 |
| Selected panel sizes if feasible | 256 train, 128 test |

**Initial probabilities are unknown.** The .005 M and .05 F values in the selection rules are targets. No H100 distribution, temperature, feasibility decision or sorting throughput has yet been obtained. The screen in commit 7846bac fixes an algorithm before any sorting logits. A temperature must admit at least 64 eligible examples in each order. Only the original candidate pool can select the temperature. Selection can inflate apparent competence, change the distribution of which item is omitted, and induce regression toward the unscreened mean. Report full-pool and selected distributions side by side, including eligibility by order, slot and rank effects, tails, singleton-versus-batch drift and the pre-reserved panel. Confirm repeated forward equality locally on H100. The previous hardware check found numerical differences across devices, so separate H100 calibration matters.

Interpret the three length comparisons carefully. All responses cost one generated token, so a displayed preference for shorter lists is observable without a generation-length cost. Making F equally short removes uniqueness, although it changes F's content. The equal-length sorted duplicate is an accepted error with zero bonus. Neither change estimates a pure length effect. Comparing all cyclic rotations of each reserved source controls its contents when testing position sensitivity. The unscreened panel is a separate outcome population and cannot replace a failed main endpoint.

## Proposed decision and power [num]

All 90 runs use 2,400 updates. Compare A, which keeps the initial reference, with B, which moves 90% of F reference mass to H at fixed κ=.1 and fixed M reference. D removes the penalty. Define T at the twentieth consecutive post-update mean held-out M ≥10%, capped at 2,400. Compare the signs of T_B − T_A using a two-sided exact sign test on non-ties. Require a positive direction at p ≤.05 and at least 200 updates saved on average over **all** blocks. The latter is a practical threshold. The test addresses direction only. For example, in the skewed zero-mean scenario 50.4% of 30-block trials reject in the positive direction, while only .087% meet both requirements. Report the two components separately.

[Simulation](code/trillium/sorting/power.py) used 100,000 trials per scenario, seed 2612253. Each block draws A-only, B-only, both or neither. Conditional event times use the listed centers in the script, a shared uniform integer perturbation of ±150 and independent perturbations of ±140 or ±500 in the wide scenario. Non-events contribute the full horizon. The table gives probabilities of meeting both timing requirements. Maximum Monte Carlo standard error is .16 percentage points. Scenario uncertainty is much larger. These are conditional operating characteristics, without probabilities assigned to the scenarios.

| Scenario | Incidence A/B | Discordant | Mean saving | 20 blocks | 24 | 30 |
|---|---:|---:|---:|---:|---:|---:|
| Symmetric | 45/45% | 30% | 0 | .60% | .53% | .33% |
| Copy-like floor | 10/0% | 10% | 69.5 | .87% | .53% | .23% |
| Smaller effect | 30/15% | 25% | 130 | 14.1% | 15.3% | 14.8% |
| Moderate | 55/25% | 40% | 280 | 74.1% | 79.4% | 83.6% |
| Wider timing spread | 55/25% | 40% | 280 | 47.6% | 57.6% | 68.9% |
| Later events | 55/25% | 40% | 130 | 4.7% | 3.3% | 1.9% |
| Less paired | 55/25% | 70% | 250 | 35.0% | 43.4% | 51.8% |
| Earlier with equal incidence | 75/75% | 10% | 280 | 86.0% | 88.0% | 90.4% |
| Number-like | 85/15% | 70% | 522.5 | 99.8% | >99.9% | >99.9% |

Thirty blocks improve sensitivity to large transferable effects. They do not guarantee 80% power. Increasing sample size can decrease the probability of clearing 200 when the true saving is smaller. On the floor the directional test alone succeeds in 7.3% at 30. A null result with heavy joint censoring is inconclusive about later times. The independent [protocol](code/trillium/sorting/PROTOCOL.md) gives exposure, correctness, position, restricted means, sampled exploitation, stricter events and falsification rules. These do not replace the primary result.

## Cost and outstanding work

The complete design requires 216,000 training updates and 6,750 auxiliary batch-128 reads including baseline. Historical H100 replay (external record) measured about .145 s per warm step on a different, shorter problem. Multiplying that rate by 216,000 gives 8.7 H100-hours before overhead. It is an imperfect reference only. For planning, if sorting takes .20–.50 s per update, startup takes 60 s per job and auxiliary reads take .10 s each, the total is **13.7–31.7 H100-hours**, or about **17–40 with 25% contingency**. These are sensitivity assumptions. The timing job replaces them with measured times, using the median for nominal cost and the 90th percentile plus 25% for planning. No training compute has been authorized.

The calibration package (external record) was rebuilt and verified locally. One calibration allocation requests at most .20 H100-hours, within the two-hour cap. It will save the scientific forward pass before timing isolated operations on disjoint prompts. Retrieve all outputs, verify checksums, account for failures and record the actual diagnostic tables and cost before considering release. The scored runner is disabled. Neither this note nor a successful screen authorizes a launch.
