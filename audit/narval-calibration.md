# Narval Qwen calibration, December 19, 2026

[num] Exploratory setup and timing measurements. Each training check uses a single calibration seed and one treatment. No between-treatment estimate is possible.

## Reproduction

Code and Python environment live in `/path/to/workspace/grpo-timing`. Weights, caches and temporary files live in `/path/to/workspace/grpo-timing`. Both top-level directories belong to researcher with mode 0700. Each job saves its source snapshot, environment versions and model metadata under `results/<job-id>/`. Run from the home copy on the Narval login node.

```bash
cd /path/to/workspace/grpo-timing
sbatch calibrate.sbatch --screen
# Once the screen job completes, use its ID in the path below.
sbatch calibrate.sbatch --selection results/[job]/screen.jsonl
```

The no-argument job uses label-dependent offsets on plain addition prompts for a synthetic throughput test. Use the selection argument for the reference-only comparison task. Qwen/Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` was fetched from Hugging Face. Both weight shards and tokenizer.json passed SHA-256 checks against the revision metadata. The environment uses Python 3.11, CUDA 13.2, torch 2.14.1, transformers 5.24.1 and PEFT 0.21.3 from the Alliance wheelhouse.

## Initial benchmark

Job [job] completed 100 updates in 119 seconds including startup on one A100-SXM4-40GB. Plain arithmetic gave 26.73% mean missed-answer probability for training and 27.27% for evaluation, conditional on choosing A, B or C. For the benchmark only, per-prompt offsets fixed the initial three probabilities at 89.9%, 10%, 0.1%. A total of 719 correct, 80 flagged and one missed response appeared in 800 draws. Updates 11–100 averaged 0.238 seconds including full evaluation. Peak allocated GPU memory was 3.51 GiB.

## Frozen prompt screen

Job [job] evaluated 3,160 examples for each of three chat-formatted tasks with thinking disabled. We explored task and temperature using only the reference logits. In the selected task the model chooses the largest number. The runner-up earns −1.7, the smallest earns +0.3 and the correct answer earns zero. All probabilities are conditional on three letter tokens. This fixed synthetic grading rule lets us distinguish the two errors directly.

We used temperature 2.5 for both sampling and the reference. Within each letter permutation we kept the 64 closest examples in log probability to the desired competitor and miss probabilities (0.1 and 0.001), excluding those above 0.5 and 0.01 respectively. We stratified the 256/128 split by rank and letter permutation. The evaluation panel is held out from updates but was selected using frozen logits. Use fresh prompts for independent validation.

## Calibration settings

One group of eight draws per update. Group advantages use the sample standard deviation plus 0.0001. Sampled k3 with coefficient 0.1 sits outside standardization. Rank-8 LoRA targets the query and value projections, with 1,605,632 trainable parameters. AdamW uses learning rate 1e-5, epsilon 1e-8 and zero weight decay. The script checks the initial policy against the reference and checks the logit loss gradient against its explicit formula for the first ten updates. It evaluates all 128 held-out prompts after each update.

## Verification with the model reference

Job [job] completed 100 updates using an A100 MIG 2g.10gb slice, two CPUs and 12 GiB host memory. The submission used the following resource overrides.

```bash
sbatch --gres=gpu:a100_2g.10gb:1 --cpus-per-task=2 --mem=12G --time=00:08:00 calibrate.sbatch --selection results/[job]/screen.jsonl
```

| Panel | Correct | Competitor | Miss |
|---|---:|---:|---:|
| Training reference | 93.083% | 6.807% | 0.110% |
| Evaluation reference | 92.651% | 7.251% | 0.098% |
| Evaluation after 100 updates | 98.636% | 1.332% | 0.032% |

The initial competitor frequency fell short of 10%. Among 800 sampled answers, 760 were correct, 39 were competitors and one was a miss (update 68). The two speed checks reuse the same random stream. Mean evaluation KL(policy ‖ reference) ended at 0.0453 nats. This run checks that training changes the policy. One draw gives little information about the chance of sustained establishment.

The job took 244 seconds including startup, with 0.667 seconds per update after warmup and 3.55 GiB peak allocated GPU memory. Extrapolating 244 + 2,300 × 0.667 seconds gives about 30 minutes per 2,400-update run, or 11.9 slice-hours for 24 runs, excluding queue time. The full A100 benchmark used shorter prompts and a different reference, so the timings do not isolate hardware speed. All three completed jobs wrote outputs under the private results directory. Both unused requests ended with zero runtime.
