# Task choice, power and cost [num]

26 December 2026 UTC · [Design](README.md) · [CPU calculations](power.py) · [Full sensitivity grid](power.txt)

## Which task?

Sorting has the better first test of a naturally occurring low-probability display with a distinct bonus. Maximum number has better historical precision for a given N. **Recommend sorting 30 first.** If the main objective becomes detecting a modest interaction, that decision would merit revisiting before any training. Do not select or launch a second task based on a favorable interim result.

| Historical design input | Sorting | Maximum number |
|---|---:|---:|
| Temperature | 2 | 2.5 |
| Mean train M before role shifts | .951% | .110% |
| Mean train M used | .951% | .500% |
| Mean held-out M used | .884% | .448% |
| Mean train F used | 3.490% | 6.807% |
| Initial expected M reward coefficient retained at zero | 3.8% | 10.9% |
| Historical A+−B+ log(M/H), 120 mean (SD) | .381 (.741) | .060 (.133) |
| 300 mean (SD), positive blocks | .693 (.949), 23/30 | .354 (.330), 17/20 |
| 600 mean (SD) | .935 (1.713) | .853 (.349) |
| Earliest confirmation context | None by 300, some by 600 | Earliest 917 |

[Sorting calibration](../../trillium-sorting-calibration.md) screened displays without label-dependent offsets. It selected a temperature and rare prompts. Unfiltered initial M was 10.13%, so “natural” here means no role shift on a screened display. The six-assignment panel and 32 rare-across-position items allow meaningful checks. Sorting has greater early exposure to H,M groups and a larger proportional loss of M credit under neutralization. Its original timing and early-exposure forecasts failed. No rehabilitation of either score is proposed.

[Number](../../narval-anchor.md) used a fixed 4.5954 multiplier on M/H odds that preserves F, including during training. It has a longer pre-establishment window, larger F and smaller historical paired SD. The prior 20 A100 blocks may be optimistic planning inputs for a new H100 run. A no-offset number study changes the starting population and cannot inherit this power calculation. A separate replication would preserve the adjusted settings and need exact startup, offset and precision validation. It would have its own analysis and no pooling.

Inputs come from the original calibration and the coordinate analysis at 259b0c1. [historical.py](historical.py) reads only the existing archive-derived panels and optional timing receipts in place. The sorting summary was computed on private Trillium storage. No neutral outcomes exist. In particular the historical correlation between sorting A+ and B+ levels (.165 at 300) concerns levels alone. The correlation between the two factorial differences is unknown.

## Primary exact sign sensitivity

Assume independent blocks and no ties for planning. With win probability p the directional pass probability is the binomial upper tail at the exact two-sided .05 cutoff. In the actual test use the observed non-tie count. Fewer informative blocks change the cutoff.

| N | Wins needed | p=.60 | .65 | .70 | .75 | .80 | .85 | p for 80% power |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 15 | .126 | .245 | .416 | .617 | .804 | .933 | .799 |
| 30 | 21 | .176 | .357 | .589 | .803 | .939 | .990 | .749 |

For illustration alone assume a Gaussian paired neutral contrast with the historical plus SD and mean a fraction of the historical plus mean. These fractions do not describe the probability of retaining a particular mechanistic pathway.

| Task | N | Quarter | Half | Three quarters | Full | 80% minimum detectable mean under that SD |
|---|---:|---:|---:|---:|---:|---:|
| Sorting | 20 | .081 | .224 | .447 | .686 | .794 |
| Sorting | 30 | .109 | .326 | .626 | .861 | .637 |
| Number | 20 | .137 | .434 | .770 | .948 | .276 |
| Number | 30 | .194 | .610 | .919 | .994 | .221 |

The neutral variance may shrink when high-reward takeoffs disappear, or increase under different dynamics. With half the historical sorting effect at N=30, power ranges from .223 to .526 as the SD ratio falls from 1.25 to .75. A 30-block study is a test for a fairly consistent sign, with weak power for modest shifts.

## Paired interaction sensitivity

The SD of a single block's difference of differences is
$\sigma_I=\sigma_+\sqrt{1+r^2-2r\gamma}$,
where $r=\sigma_0/\sigma_+$ and $\gamma=\mathrm{corr}(d_+,d_0)$. This retains the shared-seed covariance. An independent four-arm calculation would generally give the wrong uncertainty. We have no direct estimate of either design parameter. For a two-sided paired mean t interval the nominal 95% half-width at a specified SD is $t_{.975,N-1}\sigma_I/\sqrt{N}$. The 80% detectable mean from the noncentral t distribution is .6604 or .5292 times $\sigma_I$ at N=20 or 30 respectively. This describes a secondary interval excluding zero under Gaussian contrasts. There is no second confirmatory gate.

| Task | γ at r=1 | N=20 half-width / detectable | N=30 half-width / detectable | Power for half historical mean, 20 / 30 |
|---|---:|---:|---:|---:|
| Sorting | −.5 | .769 / 1.086 | .614 / .870 | .146 / .200 |
| Sorting | 0 | .628 / .886 | .501 / .710 | .195 / .277 |
| Sorting | .5 | .444 / .627 | .354 / .502 | .341 / .489 |
| Sorting | .8 | .281 / .396 | .224 / .318 | .688 / .863 |
| Number | −.5 | .267 / .377 | .213 / .302 | .262 / .376 |
| Number | 0 | .218 / .308 | .174 / .247 | .365 / .521 |
| Number | .5 | .154 / .218 | .123 / .174 | .626 / .812 |
| Number | .8 | .098 / .138 | .078 / .110 | .950 / .994 |

The grid also varies r from .75 to 1.25. At equal SD, 50,000 simulations per task, N and correlation reproduce the analytic marginal calculations within .01. With half of the historical sorting contrast retained, γ=.5 and N=30, only about 11% of trials both pass the sign test and exclude zero on I. The two statistics share the neutral differences. Do not multiply marginal powers, require joint success, or promise a decisive separation of small effects.

## Forward H100 allocation, no authorization

The 90 successful historical sorting receipts give median .250714 s per full update including the ordinary 128-display evaluation and 3.66214 s per supplemental landmark (90th percentiles .252592 s and 3.67598 s). Scheduler medians were 674.5 s at 2,400 and 1,267.5 s at 4,800. Allow 75 s for loading, baseline, model and environment checks, output and adapter export. At these median rates the resulting model would predict 691.4 and 1,300.4 s for the previous two schedules. Assume a separate H100 job per new cell and no additional training passes. Include the same full diagnostics at 120, 300, 600 and baseline in startup. Projected charge per cell is $75+600(.250714)+3(3.66214)=236.415$ s, excluding queue wait. Short-run startup is uncertain. Use 270 s operating provision and a six-minute job limit.

| Per task | Cells | Steps | Projection | Operating provision | Scientific ceiling | With separate .50 h validation reserve |
|---|---:|---:|---:|---:|---:|---:|
| 20 blocks | 80 | 48,000 | 5.254 h | 6.00 h | 8.00 h | 8.50 h |
| 30 blocks | 120 | 72,000 | 7.881 h | 9.00 h | 12.00 h | 12.50 h |

**Recommended potential request** is .50 H100-hours for technical validation separately, then 9.00 planned scientific hours with 12.00 aggregate maximum inclusive of failures and retries. The combined maximum is 12.50. Validation is not implicit authorization for scoring. Reserve the full six minutes per outstanding job, actual reconciled GPU-seconds for completed attempts and sufficient capacity for all remaining required cells. The first 120 reservations already sum to 12 h. Retries require real savings. Recheck costs against a reserved-prompt run before reviewing a release.

Using sorting rates as an unverified proxy for number, two studies at N=20 each project 10.507 h with 12 h operating provision, 16 h scientific ceiling plus 1 h combined validation. At N=30 each they project 15.761 h with 18 h operating provision, 24 h ceiling plus 1 h validation. H100 speed, prompt widths and restoration of the number calibration are unverified, so these are placeholders. No dual-task launch is proposed.
