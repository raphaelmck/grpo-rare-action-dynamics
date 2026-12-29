# Evidence used in the five-arm revision

## What is reproducible here

The five CSV files in this directory are **rounded aggregate transcriptions**. They contain no imputed trajectories. Means, contrasts and intervals were rounded separately. Rounding the arm means before differencing can shift the last displayed digit. Blank fields mean the count or effect was not transcribed. No blank is counted as a zero.

| File | Source and unit |
|---|---|
| [landmarks.csv](landmarks.csv) | Completed five-arm report, within-display mean log M/H contrasts. Counts are wins, losses and ties for the first arm. The [checkpoint assessment](../../audit/code/trillium/sort5a-delay/README.md) also records A0 versus P0 at 120, 300 and 600. |
| [levels.csv](levels.csv) | Same report, screened held-out levels and mean counts through 300. Absolute levels and average within-display error share are in percent. Counts are per run apart from blocks_positive_M. |
| [contrasts.csv](contrasts.csv) | Same report, log M/H, log M/F and absolute M in percentage points at 300. Interaction is (A+ minus B+) minus (A0 minus B0). |
| [panels.csv](panels.csv) | Same report, screened and extended readouts at 300. B and P denote A0 minus that neutral control. These panels share policies. |
| [timing.csv](timing.csv) | Previous [number](../../audit/narval-anchor.md), [copy](../../audit/narval-copy-anchor.md) and sorting (external record) aggregate records, 2,400 cap. Saving is B minus A in updates. See the reported sorting endpoints (external record). |

The execution record (external record) establishes the release, completeness and manifest chain. It is not a local scientific results table. Release e0d0a7778240af39e01deafe388f5b05b691da10 used the [scope](../../audit/code/trillium/sort5a/SCOPE.md), [bonus design](../../audit/code/reference-bonus/README.md) and [proportional addition](../../audit/code/proportional-control/README.md). In this revision the complete five-arm report was read in place on Trillium. Its report-v1/final.sha256 digest matched 9c8752ec03254b81f9ba1efd51e7d006d7647141b75438351d97782ec73133aa and the manifest check passed. The report-level findings include coefficient asymmetry, bonus interactions, errors by role, incidence and sensitivity panels. This establishes file integrity, not an independent analysis of the underlying trajectories. The 300 landmark is not a restorable checkpoint.

The earlier Sort 1 independent review still records pending access (external record). Automatic approval review rejected a separate remote listing involving that older archive on this basis. No older private outcome files were retrieved. We use its reported aggregate statistics, the [power summary](../../audit/code/reference-bonus/POWER.md) and the [historical decision rules](../../audit/code/trillium/sorting/amendment/PREDICTIONS.md). This limitation does not affect the completed five-arm manifest check. No continuation outcomes were sought.

## Reproduction boundaries

From manuscript run make pdf for the local figure and TeX build. It reads the rounded CSVs and the public-in-workspace [digit pairs](../../research/sorting-transfer-check/paired.csv). make verify additionally requires the original project environment, local calibration records and the existing private digit features and fitted arrays. It recomputes the two exact sign decisions from counts, confidence limits, exponentiated means, consistency of rounded tables, historical timing counts, digit block bootstrap and signs, and archived natural FP32 estimates. It runs the source CPU checks, then reruns the saved digit evaluation in a temporary working directory under build with linked read-only inputs. It does not retrain models or recompute five-arm intervals from individual trajectories. The private arrays do not enter the paper package.

See checks (external record), design hashes (external record), other input hashes (external record), [figure script](../figure.py) and audit script (external record). Historical sources include the [precision reconciliation](../../audit/narval-replay-reconciliation.md), [scaling handoff](../../research/grpo-timing-theory/RARITY_HANDOFF.md), [digit plan](../../research/sorting-transfer-check/PLAN.md) and [digit analysis](../../research/sorting-transfer-check/README.md). The [v3 continuation amendment](../../audit/code/trillium/sort5a-factorial/release/AMENDMENT.md) supersedes the earlier D-first proposal. That amendment supplies definitions only.
