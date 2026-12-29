# Replication

The [protocol](PROTOCOL.md), code hashes and predictions were recorded first (`results/protocol_sha256.txt`). CPU only.

## Frozen holdout, ρ=.01

| Arm | Forecast | Observed (4,096 paths) | Error |
|---|---:|---:|---:|
| Full groups | .7334 | 3,025 = **.7385** ± .0069 | +.005 |
| F,M update suppressed | .4013 | 1,697 = **.4143** ± .0077 | +.013 |
| Difference | > .20 | **.324** ± .010 | |

**All three criteria pass.** (± is one standard error.) My recomputed budget, 140.670683, and center, 1.0123478, agree
with the target.

**What this establishes.** F,M updates matter, and by about the predicted amount.
**What it does not.** The first-order center predicts .7558, which would also have passed. At 2,048 paths the two
forecasts are only 2.3 standard errors apart, and the ±.05 band is wider than the gap between them.

## Exploratory checks

**E1. Exact against first-order center** (262,144 paths per arm). Full .7399, control .4066. The control shows that the
Gaussian law itself is off by .005 here, so I compare probit differences, which removes shared bias.

| | Probit(full) − probit(control) |
|---|---:|
| Observed | .879 ± .004 |
| Exact center | .873 |
| First order | .943 |

The first-order center is rejected (17 standard errors). The exact center is within 2.

**E2. Group size 8** (16,384 paths per arm, ρ=.01). New territory: the target tested this law only at G=2.

| Gap ratio g | c\*I_b | Predicted, full | Observed, full | Observed, lone-outlier control (.4013) |
|---:|---:|---:|---:|---:|
| .176 | −1.91 | .055 | .057 | .411 |
| .579 | 0 | .388 | .390 | .414 |
| 5 | +2.94 | .966 | .973 | .410 |

The sign reverses as predicted, and the effect nearly disappears at the predicted reward ratio.

**E3. Steps far below ρ²** (G=2, ρ=.02, 4,096 paths). The coupling is set so that the first-order center predicts .4013
throughout.

| s₁/ρ² | Exact center | Observed |
|---:|---:|---:|
| 4 | .360 | .367 |
| .1 | .176 | .188 |
| .01 | .008 | .006 |

This is the one regime where the separating curve is needed, and there it works.

**E4. Fixed step at the project's constants** (G=8, A=2, C=3, b=.068, step 1, 100,000 paths).

| c | ρ | Observed | Theorem 1 limit | Race with actual d | Race plus mixed-group center |
|---:|---:|---:|---:|---:|---:|
| 4 | .01 | .878 | .917 | .890 | .886 |
| 7.35 | .01 | **.265** | **.412** | .261 | .251 |
| 7.35 | .0025 | .377 | .412 | .376 | .374 |
| 12 | .01 | .014 | .075 | .010 | .008 |

**The limit law misses badly at ρ=.01.** The cause is not mixed groups: replacing d₀ by the actual d repairs most of
the error, and the mixed-group term moves the forecast by at most .010. The last two columns are post hoc.

**E5. Short horizons** (G=2, first hit at .5, 400,000 paths). Added after seeing the holdout.

| ρ | Groups in the budget | Full: predicted / observed | Control: predicted / observed |
|---:|---:|---:|---:|
| .1 | 2,600 | .611 / .575 | .401 / .334 |
| .05 | 4×10⁹ | .665 / .679 | .401 / .402 |

The asymptotic forecasts are rough at ρ=.1, but the gap of .24 is real and reachable.

## The target's own results

Its script, run in a scratch copy, reproduced all six recorded hashes. Reading its simulators afterwards, I found no
errors: the F,M step, the null-group clock and the thinning step are right.

## Simulator validation

The event chain agrees with a literal one-group-at-a-time sampler in 8 cells at 10⁶ paths each (largest |z| 1.7).

To rerun: build `checks/holdout.cpp` and `checks/general.cpp` with `c++ -std=c++17 -O3` into a directory W named after
their files, then from `checks/` run `bash run_all.sh holdout W` and `bash run_all.sh exploratory W`.
