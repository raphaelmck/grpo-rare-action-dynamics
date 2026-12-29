# Sort 1 • amended implementation and technical audit

[Protocol](PROTOCOL.md) · [Prediction definitions](PREDICTIONS.md) · Technical report (external record)

The 90-run inventory (external record) is a plan only. The [original design](../PROTOCOL.md) remains in place for audit. The follow-up implementation lives in this directory. The sole batch script accepts the pinned validation manifest, rejects arrays and invokes the technical-only entry point. production.authorize rejects every scored configuration before data access or allocation. There is no scored scheduler or active release. Never stage the historical switch or any scientific trajectory as a technical fixture.

## Code paths

- study.py fixes indices, horizons, inputs and strata. Technical input IDs 12672–12799 are the final 128 reserved source multisets. The first 64 fill 256 training displays using four orders. The other 64 supply 128 displayed held-out prompts using two orders. The auxiliary batch shapes reuse all 128 technical sources, including training items, purely to exercise the exact shapes. A separate seed supplies the technical startup arrays. Nothing is selected using technical outcomes.
- production.py uses the same trajectory, initial checks, archive writer and hashing logic for both layouts. The short run uses the production event window and optimizer. The technical marker grid is 0, 6, 12, 24, 48, 72 and 96. Early exposure uses 12 as a test clock. The first technical block also runs all arms at 48 without supplemental post-step evaluations. These controls still verify startup and retain every ordinary held-out evaluation.
- validate_archive.py reconstructs draws and checks the update against a NumPy score-function calculation. Archives include training and held-out logits, prompts, sampled roles, advantages and reward and KL logit gradients. The receipt binds the NPZ digest to a run ID and environment, startup, state and RNG fingerprints, wall/IO times and peak allocated memory. The original-run and control boundary fingerprints cover every adapter, both optimizer moments and clocks. The technical manifest covers the actual H100 package. The separate review manifest also covers the CPU collector.
- collect.py requires the complete inventory and rejects schema, fingerprint or replay failures. Its technical entry point cannot load scientific study archives. The later study collector expects a validated root of numbered archives and receipts, and the original calibration directory. Original runs have 2,401 or 4,801 displayed rows including baseline. Each landmark has 1,920 supplementary rows and six batches of 128. All six assignments use source order. The original display is verified by looking up its own assignment.
- outcomes.py reads immutable prefixes. The extended event uses the complete contiguous trace. Every output uses one of three comparisons, A/B at each horizon or A/D up to 2,400. Prediction flags are emitted only in the scientific A/B primary cell. Technical mode has no confirmatory scores. Every detail vector contains left mean, right mean, signed gap, lower and upper paired bounds, median gap, positive, tied and negative counts. For capped times use right minus left, otherwise left minus right. Ratios divide comparison-arm restricted mean by A. Pair counts give A only, comparison only, both, neither. Each NPZ trajectory file is per block-arm. The mean curves include incidence. The analysis JSON retains block values at each horizon. The raw archives support independent rescoring.
- budget.py calculates point estimates and conservative allocations from complete technical receipts and Slurm accounting. Tests use synthetic thresholds and pre-existing forward data, plus private technical files when specified.

## Reproduction on CPU

From the repository root, with the private receipts and raw validation directory intact, use the commands below. They create a fresh audit directory and submit nothing. Treat arrays as private. Raw GPU logs, technical traces and analysis outputs stay in the local private backup or private Trillium storage.

```bash
set -eo pipefail
umask 077
A=audit/code/trillium/sorting/amendment
Z=audit/results/trillium-sort1
Y="$Z/technical"
W=../local-inputs/validation1/final/[job]
export PYTHONPATH="$A:$A/..:audit/code/narval"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P=.venv/bin/python
tmp=$(mktemp -d)
shasum -a 256 -c "$Z/review.sha256"
shasum -a 256 -c "$Z/calibrated.sha256"
shasum -a 256 -c "$Y/review.sha256"
"$P" -B "$A/package.py" "$tmp/src"
cmp "$tmp/src/source.sha256" "$Y/source.sha256"
(cd "$tmp/src" && shasum -a 256 -c source.sha256)
(cd "$W" && shasum -a 256 -c outputs.sha256)
cmp "$Y/outputs.sha256" "$W/outputs.sha256"
"$P" -B "$A/tests.py" "$Z" "$W" "$Y/source.sha256"
"$P" -B "$A/collect.py" technical-only "$W" "$Y/source.sha256" "$tmp/replay"
"$P" -B "$A/check_results.py" "$W" "$tmp/replay"
"$P" -B "$A/inventory.py" > "$tmp/plan.csv"
cmp "$tmp/plan.csv" "$Y/plan.csv"
"$P" -B "$A/budget.py" "$W" > "$tmp/budget.json"
cmp "$tmp/budget.json" "$Y/budget.json"
```

All scored execution remains disabled pending explicit authorization. Before that later release, require a reviewed launch diff and pinned source manifest, the exact archived inputs, new private output directories, arm-specific Slurm limits, index inventory and budget enforcement. Keep the validation package and the original candidate unchanged. No outcome-based tuning or score-dependent retry is part of the design.
