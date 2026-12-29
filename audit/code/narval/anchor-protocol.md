# Reference-mass intervention on the original maximum-number task

Freeze before submission. Score the existing [predictions](../../../research/grpo-timing-theory/PREDICTIONS.md) verbatim (SHA-256 99cd6b0ad4766310cc56f5661326ab03909cfc02b665bf8de422d952e141744f). We already saw the other experiments. This is a prospective test on 20 unused seed blocks without selection by discovery or establishment. It is not an independent registration.

Use the [replication task and optimizer](replication-protocol.md), same frozen 256 training prompts and 128 held-out prompts, Qwen3-1.7B on A100 2g.10gb slices, rank-8 q/v LoRA, temperature 2.5 and AdamW with learning rate 0.00001, ε = 10⁻⁸, no decay. Keep the adjusted 0.5% initial policy common to all four arms. Pair adapter initialization, prompts and inverse-CDF uniforms across arms. One on-policy group of eight per update supplies both reward and sampled k3. Standardize rewards (0, −1.7, +0.3) with the sample SD plus 0.0001. Add KL separately. For 20 seeds 115001 + 10j, j = 0,…,19, use array index 4j plus 0–3 for A–D.

| Arm | κ | s | Training reference |
|---|---:|---:|---|
| A | .1 | 1 | original |
| B | .1 | .1 | move 90% of competitor reference mass to correct |
| C | .01 | 1 | original |
| D | 0 | 1 | original |

If the adjusted frozen training probabilities are (h,f,m), use (h+(1−s)f,sf,m) only for the training log reference. No logit shift beyond the one shared with the replication. For held-out KL reporting use the same original evaluation reference throughout. B and C match κ times the competitor reference mass. Neither is a masked gradient.

## Scoring

E is the sum of eight times the pre-update probability of the miss on each scheduled training prompt through update 600, inclusive. T is the twentieth consecutive held-out mean miss probability ≥0.10, capped at update 2,400 for non-events. Report incidence separately. Also report the replication's stricter 20-step all-position endpoint and achieved held-out KL.

* Primary prediction passes only if E_A > E_B for at least 14 of 20 paired seeds and mean(T_B − T_A) ≥200. A tie in exposure is not a win.
* Stronger forecast requires both |mean(B − C)| < 0.5 |mean(A − C)| for E and the same inequality for T. Show both signed gaps, ties and B − D.
* Independent one-step prediction. At updates 200, 400 and 600 of A before sampling, clone the current policy and AdamW state, including the clock. Use seven correct and one competitor on that update's scheduled prompt. Take one step with A or B reference, then restore the parent. Compute change in each panel mean log odds (competitor versus correct and miss versus correct), A minus B. Average equally across three checkpoints per seed and then over all seeds. Require both means positive and the ratio of pooled miss to competitor changes in [0.2,0.8]. Report a zero denominator as undefined and a failed test. Also compute panel directional derivatives along each raw ascent gradient without optimizer or learning-rate scaling, using four-prompt batches for memory. This is a diagnostic, outside the forecast.

Report paired 95% percentile intervals with 100,000 whole-seed resamples using NumPy default_rng(115000). Compute the ratio from resampled means, flag any denominator sign instability and do not drop negative denominators. Score predictions by the recorded thresholds. No additional significance gates. Report every seed and technical retry, with no replacement, selective extension or exclusion. Run 80 trajectories of 2,400 updates via `sbatch anchor.sbatch` in the private anchor1 folder, then the after-success collector.
