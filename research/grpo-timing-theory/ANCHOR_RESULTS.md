# Reference allocation and task transfer

2026-12-21 · Retrospective analysis after the [anchor](../../audit/narval-anchor.md), [on-policy omission](../../audit/narval-onpolicy.md) and [copy](../../audit/narval-transfer.md) results. [Proofs](ANCHOR.md) · [Frozen predictions](PREDICTIONS.md)

## What the anchor experiment tested

[num] The two trajectory forecasts passed. Reducing the competitor reference tenfold at fixed κ=.1 lowered confirmations from 17/20 to 3/20 and increased mean capped time by 523.05 updates. The matched-product arm also had 3/20 confirmations. B and C differed by .012 expected draws by update 600 and 19.45 capped updates. Both hit the cap together in 16 pairs. D, with zero KL, was also close in early exposure (6.687 vs 6.666 and 6.654). Passing the relative-gap criterion supplies limited evidence about exact equality, the eventual crossing-time ratio or any rarity exponent.

[num] The one-step AdamW ratio **failed** at .8198 against the frozen .800 upper cutoff. The raw-gradient ratio .766 is a different endpoint. Neither ratio estimates a constant λ without additional assumptions on the prompt geometry, gradient mixture and optimizer history. No ratio was fitted to produce the tabular results below.

## Matched products and finite rarity

[proof] Equation (1) of [ANCHOR](ANCHOR.md) separates the competitor source wb, damping κ and direct miss source dρ. With s bounded below and κ going to zero, w=κs alone indexes the leading crossover at fixed b and fixed miss reference ratio. At fixed positive κ, two arms with common w can differ even at leading order. Formula (5) is the appropriate fixed-reference limit. In tabular geometry, sufficiently reducing s at fixed κ enters a direct-restoration regime with a logarithmic timing factor. Formula (6) needs smaller SGD steps there.

[num] One-prompt model at b=.06807, r=1, independent logits, original rewards and group normalization. First-hit times below are in integrated SGD units for the deterministic expected field. The limiting coefficient is computed from (5).

| Arm | κ | s | w | Binary F | Limit of ρT | T at .5% | T at 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | .1 | 1 | .1 | .0026604 | 1.2646 | 165.28 | 63.43 |
| B | .1 | .1 | .01 | .0002646 | 3.3531 | 209.13 | 69.93 |
| C | .01 | 1 | .01 | .0002742 | 4.0016 | 212.65 | 68.95 |
| D | 0 | 1 | 0 | 0 | diverges | 222.11 | 69.75 |

At .5% B is about 1.7% faster than C in mean flow. In the rarity limit it is 16.2% faster. At 1% B is slower. The GPU point estimate at .5% has B slower by 19.45 capped updates, with interval [−44.85,98.25]. The model gives no calibrated prediction of this small signed gap. Even the A versus D order reverses at 5% in this mean flow (5.967 versus 5.910).

[proof/num] The flow expansion is T₀ plus a logarithmic term and a bounded remainder for each fixed positive anchor, as proved in (7). At .5% the A prediction T₀=252.92 has error −87.64 (actual minus leading term). Including −23.06 log(1/ρ) leaves a residual +34.57. For B and C the log coefficients are both about −243, with residuals +828 and +703 at .5%. The truncated expansion can even give negative values at this rarity. Use the integrated field here. The logarithmic terms describe the approach to the limit and are not a practical two-term interpolation for those arms.

## Copy attenuates a contrast and changes the overall dynamics

The relevant GPU comparison is A versus O, **omitting only the sampled competitor penalty**. It uses no anchor rescaling. The corresponding maximum-number baseline is the separate on-policy study. The following GPU results share the endpoint definition but differ in task, temperature, prompt screen and policy adjustments.

| [num] GPU measure, full relative to omission | Maximum number | Copy |
|---|---:|---:|
| Initial train b / ρ | 13.61 | 4.60 |
| Exposure advantage at 600 | 1.38 | .65 |
| Mean miss/correct log-odds advantage at 600 | .835 | .188 |
| Confirmations, full and omission | 17/20 and 6/20 | 2/20 and 0/20 |
| Mean capped updates saved | 552.45 | 94.55 |

[proof] Equation (8) keeps b/ρ finite when both actions start rare. The ratio enters the dynamics through the initial supply of negative competitor updates. The early y contrast has zero first derivative and a second derivative proportional to the competitor's initial suppression rate. With too little competitor mass the sign can reverse. The theorem does not order the two empirical ratios analytically.

[num] Calculations use rounded training means, never held-out means or individual GPU outcomes. A single-prompt approximation with the same fixed geometry on both tasks yields the following. “Joint” divides the limiting constants in (8) by actual ρ. “Exact” integrates the 45-state expectation at the actual starting probabilities. “Savings” is omission time minus full time. The middle row changes only b and its matching anchor while preserving ρ.

| b | ρ | Joint savings | Exact full T | Exact omit T | Exact savings | Initial y-gap curvature |
|---:|---:|---:|---:|---:|---:|---:|
| .06807 | .00500 | 49.08 | 165.28 | 210.03 | 44.75 | .001621 |
| .02314 | .00500 | 4.87 | 103.20 | 108.00 | 4.80 | .000212 |
| .02314 | .00503 | 4.77 | 102.32 | 107.02 | 4.70 | .000212 |

At common flow time 40, before these crossings, the y advantage decreases from .1313 to .0433 and integrated exposure advantage from .0461 to .0236. This choice of time illustrates the direction. It has no mapping to update 600. At flow time 100, close to the copy crossing, the y advantage is **larger** on copy (.721 versus .445). Attenuation at a fixed time is not uniform. With overlap .5 (λ=.75, chosen for sensitivity), exact savings fall from 1004.22 to 85.62 and both copy arms are again faster.

[num] Sampled tabular SGD, 1,024 matched paths, η=.05, integrated time cap 1,600. All paths confirmed by the cap. The paired standard error is over simulation seeds. Integrated exposure is η times cumulative expected draws through flow time 40 or confirmation, whichever comes first.

| b | ρ | Mean full T | Mean omit T | Savings ± SE | Exposure advantage ± SE |
|---:|---:|---:|---:|---:|---:|
| .06807 | .00500 | 170.88 | 220.47 | 49.59 ± .81 | .04594 ± .00053 |
| .02314 | .00500 | 106.89 | 112.30 | 5.42 ± .19 | .02456 ± .00068 |
| .02314 | .00503 | 105.99 | 111.22 | 5.23 ± .19 | .02436 ± .00066 |

At η=.2 the first and last savings are 61.99 and 6.90. The direction survives the step change. The disappearance of most of the timing **difference** is compatible with reduced competitor mass. The proxy also predicts **earlier absolute crossings for both copy arms**. The GPU study instead has substantially fewer full-arm confirmations and a higher mean capped time. The copy primary test failed (two discordant pairs, exact p=.50). The model cannot explain that incidence result by competitor mass alone.

**Conjecture.** Copy may transmit miss reinforcement less effectively across prompts, or may have a smaller effective optimizer step. A retrospective diagnostic would compare the panel response to one 7H/1M group and to one 7H/1F group at matched probabilities, preserving Adam state separately on each task. A change confined to competitor opportunities and a change in cross-prompt miss reinforcement predict different responses. This is an untested suggestion, not an amendment to the frozen forecasts.

## Computational checks

* [anchor_flow.py](anchor_flow.py) and [output](anchor_flow.txt) use LSODA for the full expected field, complex-step partial derivatives for (7), and the independent scalar reductions (4) and (8). The integrals truncate at V=40 and 80 respectively. Extreme-rarity examples serve as convergence checks.
* [anchor_paths.cpp](anchor_paths.cpp) and [output](anchor_paths.txt) use matched inverse-CDF uniforms in H,F,M order and independent seed blocks starting at 381210. The simulation uses initial logits and a separate anchor. The O arm zeroes only the sampled F penalty before score subtraction.
* [anchor_check.py](anchor_check.py) and [output](anchor_check.txt) verify the forecast hash, enumerate 6,561 ordered groups for each of 21 settings, cross-check the original unmasked code and DOP853, test joint and critical limits, compare log coefficients with finite differences across rarities and check the bounded residual in the direct regime. These tests support implementation consistency. They cannot certify a stochastic asymptotic proof.

From this directory, using CPU only,

```sh
../../.venv/bin/python -B anchor_flow.py > anchor_flow.txt
../../.venv/bin/python -B anchor_check.py > anchor_check.txt
c++ -std=c++17 -O3 -Wall -Wextra anchor_paths.cpp -o /tmp/grpo_anchor_paths
/tmp/grpo_anchor_paths > anchor_paths.txt
```
