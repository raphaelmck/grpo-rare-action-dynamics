# Sort 1 • review and reproduction

[Decision record](SELECTION.md) · [Prospective protocol candidate](PROTOCOL.md) · [Scientific review](../../../trillium-sorting.md)

The training implementation is intentionally disabled. There is no scored job script. The calibration package contains only the forward evaluation, a restored-state timer, two unchanged Narval helper modules, the selection record and the restricted calibration job. It contains no scored entry point, model weights, switch states, outcome data or keys.

## CPU audit

From the repository root with the project virtual environment, run the following. No SSH or model weights are involved. A fresh temporary directory keeps the reviewed outputs intact.

```bash
set -eo pipefail
umask 077
S=audit/code/trillium/sorting
Z=audit/results/trillium-sort1
export PYTHONPATH="$S:audit/code/narval"
P=.venv/bin/python
tmp=$(mktemp -d)
"$P" -B "$S/checks.py" > "$tmp/checks.txt"
"$P" -B "$S/check_analysis.py" > "$tmp/check-analysis.txt"
"$P" -B "$S/power.py" "$tmp/power.csv"
"$P" -B "$S/package_calibration.py" "$tmp/src"
for file in checks.txt check-analysis.txt power.csv
do
  cmp "$tmp/$file" "$Z/$file"
done
cmp "$tmp/src/calibration.sha256" "$Z/calibration.sha256"
(cd "$tmp/src" && shasum -a 256 -c calibration.sha256)
bash -n "$S/calibration.sbatch"
shasum -a 256 -c "$Z/review.sha256"
```

[checks.py](checks.py) checks every ordered pair of tuples of lengths 0–5 over three symbols. It parses every rendered prompt again, validates role mapping, action properties, duplicate and multiset semantics, panel disjointness by multiset and all orders. It checks the screen on synthetic feasible and infeasible inputs, the reference transformation and original autograd check for 45 group counts × 3 arms at zero learning rate. [check_analysis.py](check_analysis.py) includes only fixtures, with a round trip through the calibration reader, exact-test comparison with SciPy, event and censoring boundaries, seeded draw replay and corrupted-input rejection. No fixture estimates the behavior of Qwen.

## Analysis review

[run_sort.py](run_sort.py) is the disabled code for later review. The collection contract for [analyze.py](analyze.py) requires exactly the expected indices 0 through 89 as individual NPZs with the calibrated arrays. Check run manifests and file hashes independently before collection. Use the calibration directory and the complete trajectory directory as the two analysis arguments. Record tool versions with outputs. Never activate the runner as part of calibration.
