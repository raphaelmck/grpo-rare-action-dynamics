# Numerical amendment before scientific execution

28 December 2026 UTC. This supersedes only the numerical and execution details listed below in FREEZE.md. The original source digest is 154de857287e93fb7996854652af45d9b95cb3ee5efd633f96e326ac4c4f99ad.

The CPU login refused the original GPU submission without a booking. The BF16 technical job stopped at the initial packed versus ordinary serial test, before any optimization. Absolute unscaled logit errors were .8554344 for prefix 94 and 1.0905914 for 99. The second exceeded 1.0. Slurm charged 36 seconds. The original directory and logs remain intact. No scientific task was submitted on that version.

* Use sort-cross-v2 and the same model files. As in the CPU experiments, load the stored weights into FP32 and compute the entire live model in FP32, with highest float32 matmul precision. Require absolute unscaled logit discrepancy below .005 for every checked path. Collect matching head features at this precision. This is a different numerical procedure from BF16. No BF16 observation enters scientific analysis.
* Rerun the same disjoint engineering seed in a separate reservation after manual diagnosis. Preserve all frozen scientific stream IDs, code for estimands, optimizer settings, hypotheses, denominators, screens and failure rules. No scientific outcomes were available at amendment.
* Submit GPU work on the GPU login and the reduction on the CPU login. Maximum 17 minutes per new allocation, four concurrently. Including the entire first reservation this reserves at most 18 + 61 × 17 = 1055 H100-minutes, below 18.3 hours. No automatic retries. Keep all failed runs.
