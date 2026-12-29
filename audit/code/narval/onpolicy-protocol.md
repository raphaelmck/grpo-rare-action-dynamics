# Fresh-seed on-policy intervention on the runner-up k3 term

Freeze locally before submission. Test whether removing the runner-up contribution to sampled k3 reduces establishment by update 2,400. The [short experiment](action-protocol.md) informed this prediction. Use 20 fresh training seeds on the [same fixed task](replication-protocol.md). No old paths enter the estimates.

## Design

Run seed 93001 + 10j for j = 0,…,19, with indices 3j, 3j+1 and 3j+2 for full k3, omit runner-up and no KL. Pair LoRA initialization, prompt order and the stream of independent uniforms across conditions within a seed. At every update draw a single group of eight from the current policy, using it for both rewards and KL. Each policy samples its own answers. No forced groups, reward replay or state forks.

Use κ = 0.1 for full and omit, 0 for no KL. For omit, zero only the sampled k3 terms on the runner-up role before differentiation through softmax. Keep the divisor eight and all reward advantages, including those on the runner-up. This is a gradient intervention, not a KL divergence. Use the existing sampled-role masks 7, 5, 0 for full, omit and no KL.

Keep Qwen3-1.7B, A100 2g.10gb slices, rank-8 q/v LoRA, temperature 2.5, AdamW with learning rate 10⁻⁵, ε = 10⁻⁸ and no weight decay. Reuse frozen screen e07b5afae763d60ed243d8f531d4e15a57e3ae280df8aabd6fa3fcaa488ecfec and the same 256 training and 128 evaluation prompts. Keep the fixed label-dependent logit adjustments throughout (training mean miss probability 0.5% at initialization). The largest, runner-up and smallest numbers receive 0, −1.7 and +0.3 respectively. Use sample standard deviation plus 0.0001 and add KL outside standardization. All runs last 2,400 updates. Retry only technical failures at the assigned index. No outcome-based exclusions, stopping or substitutions.

## Outcomes

Establishment time is the twentieth consecutive post-update evaluation with mean miss probability ≥10%. Primary contrast is paired establishment incidence by 2,400, full minus omit. Test with a two-sided exact McNemar test at 0.05. Support the prediction if the difference is positive and the test rejects. If supported, test full minus no KL by the same rule at 0.05 in fixed sequence to check replication. Omit minus no KL is descriptive. A zero observed difference does not establish equivalence. Report all discordant counts and differences.

Report the stricter event of ≥50% mean miss probability in each of the three possible miss-letter positions for 20 consecutive evaluations. Report incidence, mean time capped at the budget, expected and realized cumulative miss draws, runner-up counts, held-out correct and miss probabilities and achieved categorical KL(policy ‖ reference) at updates 120, 600, 1,200 and 2,400. Report first positive-advantage miss, and compare the mean miss-minus-correct logit gap at update 600, descriptively. Use 100,000 paired seed-block resamples with NumPy default_rng(93000) for descriptive percentile 95% intervals on final differences in incidence, capped time savings and the gap at 600. No extrapolation beyond the budget or generalization to other tasks.

Submit from the private onpolicy1 directory using `sbatch onpolicy.sbatch`. Collect only after all array jobs succeed.
