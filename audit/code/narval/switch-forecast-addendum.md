# Reference-switch forecast addendum · December 22, 2026

**Prepared before any scored continuation.** The [original analysis plan](switch-protocol.md) remains byte-for-byte unchanged. The pending prediction file mentioned there has arrived. Its verbatim forecast text (external record) was recorded by the theory chat at 14:23:45 UTC with access to the existing prefixes. Its internal relative link resolves from the original theory directory. The referenced [measurement report](../../narval-measurement.md) is linked here for convenience. The forecasts are locally timestamped, without independent registration. The forecast author reports no access to the new precision results before recording. This implementation was written after seeing FP32 fixed-state results and before any scored switch launch. It uses no FP32 substitutions.

The machine-readable binding (external record) pins both documents by SHA-256. [Forecast scoring](switch_forecasts.py) is separate from the experimental protocol's two statistical decisions. Both forecasts use strict inequalities of pooled estimates, and ties fail. Any missing required trajectory or input makes that test incomplete. Complete all 80 branches before opening the scored analysis. Save all signed margins, 95% descriptive whole-block percentile intervals and leave-one-block-out ranges and pass counts. No additional interval or significance gate.

## Fractional persistence

For g ∈ {x,y}, D_g is the paired A−B difference at update 600, averaged over 20 blocks. E_g averages [(AA−BA)+(AB−BB)]/2 over the same blocks after averaging within each arm over post-update observations 1001 through 1200 inclusive. Compute absolute values and products **after pooling**, including inside each whole-block resample. Pass only if both D_x − |E_x| and E_y D_x − |E_x| D_y are strictly positive. Output the two contrasts under common late treatment, arm means and block values in successive 200-update windows. Prefix evaluation f was not recorded at all steps and remains absent. Suffix f and m are logged directly.

## Timing order

Use mean capped confirmation times C from the protocol's main event. Pass only if C_BA − C_AA, C_AB − C_BA and C_BB − C_AB are all strictly positive. The order is AA, BA, AB, BB from earliest to latest. Report individual counts and the joint censoring matrix in array order AA, AB, BA, BB. A confirmation at 2,400 is an event even when its capped time ties a non-event. The arms have unequal treatment durations. No forecast about an equal-duration comparison follows.

## Checks and execution boundary

The CPU fixtures (external record) exercise both forecasts, exact ties, missing inputs, the window edges, a negative E_x, cancellation before taking an absolute value, censoring and serialization. Only main-event Y for AB−BB and AA−AB receives the original multiplicity-adjusted statistical gates. Secondary endpoints retain descriptive uncertainty. The runner verifies the frozen source hashes. No release authorization file has been created and no switch outcomes were generated or inspected.
