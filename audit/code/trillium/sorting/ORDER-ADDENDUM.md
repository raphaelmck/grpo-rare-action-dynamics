# Sort 1 • proposed additional diagnostic and calibration audit

**25 December 2026 UTC. Review candidate only.** This proposal follows the [calibration results](../../../trillium-sorting-calibration.md) and precedes any comparative training. The original [selection](SELECTION.md) and [protocol](PROTOCOL.md) are unchanged. The six-order audit was exploratory, motivated by large position effects in the unfiltered panel. No training outcomes were available for this decision.

## Why add this readout

The original 128-item panel conditions on one answer assignment per item. The original 384 unfiltered items and two rotations test a different population with a high mean omission probability at baseline. A within-item diagnostic can separate transfer across displayed assignments from transfer to different lists.

Keep the exact selected train and test prompts, order, temperature 2, all scheduled updates, A/B/D definitions, gates, timing windows and previous diagnostics. Do not select or drop any source by its other-order logits. At updates 0, 120, 600, 1,200 and 2,400, read all six choices of role assignment for each of the 128 held-out lists, in six fixed batches. Use the same temperature-scaled BF16 model and FP32 projection. Each batch contains one order for all 128 sources, in the original held-out source order. No gradients or random draws. Require the selected displays to reproduce the original panel exactly. Require the six-order baseline to equal the forward-only measurements before the study starts.

For each seed at each landmark report the mean M probability over the five other assignments per source, the mean across all six, the three means conditional on the M letter across all six, and the mean within-item range. For clarity, the other five assignments were never submitted to the original screen for that item. Report A−B and A−D descriptive paired differences with the same seed-block intervals as the [protocol](PROTOCOL.md). Do not count assignments as independent observations. Do not compute a new establishment criterion. At 2,400, if the A−B mean across the other five is zero or negative, state that the positive endpoint difference did not transfer to unseen assignments on average, if the original endpoint difference was positive. Report sign reversals by position. Positive direction alone is weak evidence when the interval is broad. Interpret timing, endpoint differences and mechanistic explanations separately.

The optional code diff (external record) is stored for review without applying it to the original runner. It requires [order_readout.py](order_readout.py) and the original forward audit data. It preserves the disabled release guard. The original IDs and token-prefix hash must still match. Run the independent review and resolve any release issues before requesting approval to launch. Any approved launch should pin the resulting implementation, environments, protocol and exact forward inputs separately. No scored script is deployed in this phase.

## Independent reproduction

Work from the repository root in the project virtual environment. The two job directories contain the original GPU arrays and Slurm accounting. Calibration logits are FP32, before temperature scaling. The second array has axes format (main, two short, equal), assignment in task.ORDERS, source (256 train then 128 test), and H/F/M. The full unfiltered raw data and training-layout rows are described in [README.md](README.md). Local reader tests use CPU only.

```bash
set -eo pipefail
umask 077
S=audit/code/trillium/sorting
Z=audit/results/trillium-sort1
J="$Z/[job]"
K="$Z/[job]"
export PYTHONPATH="$S:audit/code/narval"
P=.venv/bin/python
tmp=$(mktemp -d)
shasum -a 256 -c "$Z/review.sha256"
shasum -a 256 -c "$Z/calibrated.sha256"
(cd "$J" && shasum -a 256 -c outputs.sha256)
(cd "$K" && shasum -a 256 -c outputs.sha256)
(cd "$S" && shasum -a 256 -c position.sha256)
cmp "$J/outputs.sha256" "$S/parent.sha256"
"$P" -B "$S/verify_forward.py" "$J"
"$P" -B "$S/diagnostics.py" "$J" > "$tmp/diagnostics.json"
"$P" -B "$S/distribution_table.py" "$J" > "$tmp/distributions.csv"
cmp "$tmp/distributions.csv" "$J/distributions.csv"
"$P" -B "$S/summarize_positions.py" "$J" "$K" > "$tmp/summary.json"
cmp "$tmp/summary.json" "$K/summary.json"
"$P" -B "$S/check_order_readout.py" "$Z"
git apply --check "$S/order_readout.patch"
```

The original checksums and code remain available in commit 7783ae5. The second job loaded the verified parent arrays to compare exact initial readouts, without using the study seeds. The optional module was checked on fixed baseline arrays, including a deliberate corruption. Its integrated training loop has not been run. No forecast score changes with this addendum.
