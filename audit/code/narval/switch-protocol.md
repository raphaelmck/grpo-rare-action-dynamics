# Reference switch after update 600

**Prospective analysis plan, December 21, 2026. Launch withheld.** No continuation outcomes were opened or generated. The measurement prefixes and earlier historical number and copy studies are known. This is a local design freeze. The separate forecasts, production replay checks and release manifest are still required. No scored execution is authorized by this document.

## Treatment and population

Keep all 20 maximum-number blocks from the [measurement study](../../narval-measurement.md), seeds 137001 + 10j, j = 0,…,19. Pair both early arms within each block. Branch after the update at 600, before the next prompt. There are 80 continuations of 1,800 updates each. Use the existing [screen and settings](anchor-protocol.md) and complete measurement policy and AdamW state. This design estimates effects over training randomness conditional on this task, selection rule and screen. The already observed prefixes make the realized cohort a particularly important target. No claim of independent replication on fresh tasks.

| Index within block | Stored parent | 1–600 | 601–2,400 |
|---|---|---|---|
| 0 | 4j | A | A |
| 1 | 4j | A | B |
| 2 | 4j+1 | B | A |
| 3 | 4j+1 | B | B |

A = frozen adjusted initial training probabilities (h,f,m). B = (h + 0.9f, 0.1f, m). All removed mass goes to H. Keep κ = 0.1 and the original miss reference in every arm. Compute each log reference from the archived initial logits with the existing log-space function. Never recenter at the switch. Qwen3-1.7B, BF16 base, q/v rank 8 FP32 LoRA, eval mode, temperature 2.5, unchanged number shifts, AdamW 1e−5 with (0.9,0.999), epsilon 1e−8 and zero decay. Keep all steps and moments. Use one on-policy group of eight, rewards (0,−1.7,0.3), sample SD plus 0.0001 and separate sampled k3.

Regenerate both independent Python random streams for all 2,400 steps using seed+1 for prompt indices and seed+2 for eight uniforms. Check the first 600 against the archive. Use the suffix without any reset. Each branch maps the shared uniforms through its own ordered H,F,M inverse CDF in float64. No forced replay, stopping, seed selection or branch replacement. Technical retries resume from a validated checkpoint at the same index or restart from the same post-600 state. Preserve job IDs, retry logs and all failures. If any branch cannot be recovered, withhold confirmatory scores.

## Endpoints

After every update evaluate the same 128 held-out prompts together. The main event is the twentieth consecutive update with arithmetic mean adjusted M probability ≥0.10. The strict event uses a simultaneous minimum over the three miss-letter position means ≥0.50 for 20 consecutive updates. Keep the streak across the boundary. The 40 existing prefixes have maxima 0.004875 and 0.004032 respectively (rounded up), safely below both thresholds. Use the stored prefix and the historical anchor evaluation convention after switching, including FP32 log-softmax then exp and FP64 panel averaging. Also calculate events with the measurement convention of FP64 softmax and report any discrepancies. Use actual held-out probabilities for events. Analyze the mean log ratios separately.

Let T be confirmation time, infinite if absent. Report capped time min(T,2400), incidence 1{T≤2400}, and Y = 2400 − min(T,2400). A confirmation at the last update and a censored path both have Y=0 and different incidence. Retain all censored paths and distinguish strict from main events. Never compare mean times among successes alone.

## Contrasts and gates

Compute each contrast within each block first. Use exactly the same weights for Y, incidence and continuous profiles.

| Effect | Contrast |
|---|---|
| **Primary persistence under late B** | AB − BB |
| **Primary value of continuing A after early A** | AA − AB |
| Early allocation under late A | AA − BA |
| Late allocation after early B | BA − BB |
| Average early | (AA + AB − BA − BB)/2 |
| Average late | (AA + BA − AB − BB)/2 |
| Interaction | AA − AB − BA + BB |
| Total sustained-reference contrast | AA − BB |

The two primary tests concern main-event Y only. Report individual paired means, SD, SE, 95% percentile bootstrap intervals and a two-sided Bonferroni family of paired t intervals at 97.5% each (df 19, critical value about 2.433). Call a positive primary effect supported only when its adjusted lower limit exceeds zero and its sample SE is nonzero. Report negative exclusions and degenerate samples explicitly. These small-sample t intervals are approximate under censoring and skew. Report leave-one-out ranges, raw blocks, ties and descriptive bootstrap estimates even if the primary gate fails. A zero-width empirical interval from no observed variation is uninformative about unseen outcomes.

Use NumPy default_rng(260125), 100,000 resamples of 20 whole four-arm blocks with replacement. Keep the same indices for both endpoints and all contrasts. For pairwise incidences report discordant counts in both directions and ties, arm incidence and number censored. For factorial effects report positive, negative and tied block counts. Incidence, strict outcomes, other contrasts and time-specific statistics are descriptive. No additional inferential gates. A positive late effect shows incremental value from continuing A. It cannot establish that restoration is necessary for every path. Failure of an early gate does not establish zero persistence or equivalence.

The independent theory forecast file is pending. Before release, archive it verbatim as switch-predictions.md with source and hash, and bind its explicit criteria in switch-gates.json with a checked implementation or scoring worksheet. Score every gate exactly as recorded, separately from these statistical decisions. Do not select thresholds after execution. Keep the protocol and all four arms unchanged by those forecasts. If forecasts use observed prefix information, record that information set.

## Time course and records

Save full step-level parent and branch histories. Log scheduled p, initial and active references, ordered draws, detached advantages, sampled KL weights, reward and KL gradients, mean x=log(F/H), y=log(M/H), m, held-out position means and per-prompt suffix M probabilities. Save evaluation F probability and KL to the original policy in the suffix, plus optimizer clock and moment and adapter norms at 601 and every 50 updates. The original prefixes lack dense evaluation F probabilities and moment norms. Leave those fields missing, with no reconstruction from mean log odds.

Report cumulative incidence and probability, x, y, scheduled competitor/miss probabilities, 8m expected draws, actual draws and signed inputs by update. Sum expected and actual draws, standardized M/F inputs and KL coefficients on the same horizons. Show whole-block SE curves and paired intervals at 600, 620, 700, 800, 1,000, 1,200, 1,600, 2,000 and 2,400 for the event and behavioral readouts. For persistence follow AB−BB and AA−BA from their common early difference at 600. Show signed levels, without dividing by the size of the early gap. Include post-confirmation behavior. Changes in policy and optimizer history both belong to the early treatment. The design cannot isolate mediation by miss probability, separate carryover from feature learning or establish eventual prevention.

## Precision and allocation [num]

The [historical number pairs](../../results/narval-anchor1/seeds.csv) gave a sustained A−B difference of 523.05 updates, paired SD 476.05 and 14 vs 0 discordant events. These are planning inputs only. The actual switch may have very different variances and many ties. Approximate two-sided power using the noncentral t model and the adjusted critical value follows.

| Assumed paired SD | Adjusted half-width | 100 updates | 200 | 300 | 400 |
|---|---:|---:|---:|---:|---:|
| 300 | 163 | 20% | 71% | 97% | >99% |
| 476 | 259 | 9% | 31% | 65% | 90% |
| 650 | 354 | 6% | 17% | 38% | 63% |

One discordance changes a pairwise incidence estimate by five percentage points. For a difference of 0.20 with 0.40 discordance the approximate SE is √((0.40−0.20²)/20) = 0.134. Plan for sensitivity to large effects only. A narrow equivalence conclusion would require a separately powered design.

The 40 measured number parents averaged 0.686 seconds per update after subtracting timed interventions. At that rate, 144,000 updates plus 100 seconds per job cost 29.66 A100 2g.10gb slice-hours. Allow about 37.1 with 25% contingency. The 45-minute per-job limit implies a 60 slice-hour reservation ceiling before retries. Excludes precision jobs and queueing. See the planning calculation (external record).

## Release conditions

1. Check durable copies independently and validate all 40 number post-600 states against the parent. Verify uninterrupted and restored same-reference steps on adjacent archived states for A and B including exact optimizer tensors. Check the probed and ordinary update agree. Never use a scored continuation for calibration.
2. Freeze theory predictions, gate definitions, protocol, dependencies, post-600 checksums and scripts in a separate release. The launcher fails closed without switch-release.json. A later explicit launch decision is required.
3. Check storage and runtime. Use [the branch runner](reference_switch.py) and [paired analysis](summarize_switch.py). Submit no scored work during preparation. Retain all 80 branches for analysis before inspecting outcomes.
