# Sort 1 • prediction definitions

25 December 2026 UTC, before scientific training. These definitions implement the user's decisions after the independent review (external record). The [candidate](../PROTOCOL.md) at 7783ae5 required a conjunction. We preserve that score and identify the new primary test below. No previously recorded forecasts are rescored.

## Single confirmatory question

On the frozen screened displays, does the original A allocation accelerate sustained adoption of the rewarded omission relative to B under the fixed pairing? The direction predicted is more A wins than B wins. Define a win by smaller capped confirmation time through 2,400. Let d = T_B − T_A, w count d > 0, l count d < 0 and ties count d = 0. Compute the exact two-sided binomial sign p-value on w of w+l with success probability .5. Set p = 1 for all ties. The estimand is the difference of win probabilities under this matched coupling. Conditioning on non-ties changes the denominator of the test, not the number of blocks reported.

| Score | Rule at 2,400 | Standing |
|---|---|---|
| Direction | w > l and p ≤ .05 | Sole primary test |
| Magnitude | Arithmetic mean of all 30 d values ≥200 | Separate practical forecast |
| Original joint | Both of the preceding rules | Unchanged original benchmark |
| Preservation | A has strictly greater early exposure in ≥21 blocks and positive mean exposure gain | Separate descriptive forecast |

A significant opposite direction contradicts the prediction. All other failures to pass leave direction unconfirmed. Direction can pass when magnitude fails and vice versa. A 200-update tie at the margin passes the magnitude rule. The sign test does not test the mean. Large censoring, all ties or a null result cannot establish equivalence.

## Effect size and sensitivity

At each horizon report arm-specific restricted mean confirmation times, their paired saving and ratio of restricted means, comparison arm divided by A. A ratio above one favors A. Never average within-pair ratios. Include all censored observations in the means. Report paired 95% percentile intervals for saving, ratio and incidence difference, median paired saving, range of leave-one-block-out mean savings and whether the same mean clears 50, 100, 150, 200, 300 or 400 updates. Only 200 scores magnitude. Report outcomes by both-confirmed, A-only, comparison-only, neither, plus time ties and the exact paired McNemar p-value. Incidence and timing can differ even when only one arm confirms exactly at the cap.

Use the same 100,000 paired block resamples of 30 indices, NumPy default_rng(2612254), across both horizons, A/B and A/D. Recalculate both arm means within each ratio resample. Descriptive intervals condition on the selected panels and receive no multiplicity correction. Sparse discordances and degenerate intervals must remain visible.

## Secondary reporting

At 2,400 report A versus D alongside A versus B. At 4,800 report A versus B only, including cumulative incidence curves, new confirmations in (2,400,4,800], capped time, all trajectory summaries and terminal exploitation. Keep early exposure fixed at 600. Only the A versus B 2,400-update results have prediction scores. The collector computes comparison statistics with a shared routine. In other cells the numerical indicators are diagnostics only.

When B confirms later and the incidence gap shrinks, describe catch-up within follow-up alongside the restricted means. Persistent censoring only supports an unresolved time beyond 4,800. Do not reclassify a failed primary as successful using extension, stricter timing, exposure, odds, other panels, subsets or changed margins. No causal mechanism, permanent-prevention, open-generation or general-optimizer claim follows.
