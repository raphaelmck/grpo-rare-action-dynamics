# Exploratory Trillium results at 100 updates

[num] 30 whole paired streams on 52 fixed unseen inputs. A minus P. Intervals are pointwise 95% Student intervals. M is in percentage points.

| Procedure or contrast | Δ log(M/H) | Δ initial-weight term | Δ conditional KL | Δ M |
|---|---:|---:|---:|---:|
| ar lora | -0.01123 [-0.03277, +0.01031] | +0.01456 [-0.00410, +0.03322] | -0.02580 [-0.03740, -0.01419] | -0.12441 [-0.24375, -0.00508] |
| ar head | -0.06796 [-0.12870, -0.00722] | +0.02928 [-0.00975, +0.06831] | -0.09724 [-0.17935, -0.01513] | -0.44438 [-0.77333, -0.11544] |
| three lora | -0.10628 [-0.18650, -0.02607] | -0.10628 [-0.18650, -0.02607] | +0.00000 [+0.00000, +0.00000] | -0.19742 [-0.31239, -0.08246] |
| three head | -0.00961 [-0.02277, +0.00354] | -0.00961 [-0.02277, +0.00354] | +0.00000 [+0.00000, +0.00000] | -0.30514 [-0.57174, -0.03854] |
| matched head | +0.01166 [+0.00176, +0.02156] | +0.01166 [+0.00176, +0.02156] | +0.00000 [+0.00000, +0.00000] | -0.04228 [-0.14252, +0.05796] |
| ar lora minus head | +0.05673 [-0.01141, +0.12487] | -0.01472 [-0.05531, +0.02587] | +0.07144 [-0.00978, +0.15267] | +0.31997 [-0.04868, +0.68861] |
| three lora minus head | -0.09667 [-0.17366, -0.01969] | -0.09667 [-0.17366, -0.01969] | +0.00000 [+0.00000, +0.00000] | +0.10772 [-0.15192, +0.36735] |
| interaction | +0.15340 [+0.05146, +0.25534] | +0.08195 [+0.00032, +0.16359] | +0.07144 [-0.00978, +0.15267] | +0.21225 [-0.24207, +0.66658] |
| matched minus ar head | +0.07962 [+0.01634, +0.14290] | -0.01762 [-0.05396, +0.01872] | +0.09724 [+0.01513, +0.17935] | +0.40210 [+0.06082, +0.74339] |

## Precision and interpretation

- ar_lora L has SD 0.04997, SE 0.00912, interval half-width 0.01866, approximate 90% detectable size 0.02958 and leave-one-target means from +0.00642 to +0.01681.
- ar_lora C has SD 0.03108, SE 0.00567, interval half-width 0.01161, approximate 90% detectable size 0.01840 and leave-one-target means from -0.02628 to -0.02180.
- ar_lora MH has SD 0.05769, SE 0.01053, interval half-width 0.02154, approximate 90% detectable size 0.03415 and leave-one-target means from -0.01538 to -0.00937.
- ar_lora M_pp has SD 0.31959, SE 0.05835, interval half-width 0.11934, approximate 90% detectable size 0.18917 and leave-one-target means from -0.12898 to -0.09272.
- interaction MH has SD 0.27299, SE 0.04984, interval half-width 0.10194, approximate 90% detectable size 0.16159 and leave-one-target means from +0.14711 to +0.15874.

Two-sided paired t test of the log interaction gives p = 0.00452541.

The full frozen-head directional pattern is unresolved or contradicted. Inspect the three component signs and intervals separately.
An accounting result alone cannot establish causal mediation. New streams and an independently chosen meaningful effect are required for confirmation.
Redistribution contributes in the reversal direction.
Both scales do not jointly establish a direction for incidence.
A further powered study is warranted to resolve intervals spanning zero before extrapolation.
For a prespecified meaningful difference δ, a first planning estimate is ceil((3.242 SD / δ)²) new matched blocks. No δ was set in this pilot.
