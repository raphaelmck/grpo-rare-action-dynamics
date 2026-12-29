# The penalized runner-up had the largest effect on a rare rewarded error

**Action-specific k3 experiment [num] · December 20, 2026.** With the entire reward sequence held fixed, enabling the sampled k3 term for the penalized runner-up increased the rewarded error’s odds relative to the correct answer. After 120 updates, the mean paired log-odds difference was **+0.421** (95% interval +0.249 to +0.626). That corresponds to **1.52×** the geometric mean odds. Eighteen seeds favored including the term, one favored omitting it and one tied. The prespecified two-sided sign test gave **p = 0.0000763** over 19 non-ties.

The absolute probabilities were small. With the runner-up term, the mean held-out miss probability was 0.1056%, compared with 0.0659% when omitted. The study identifies a short-run effect on the policy in a controlled task. Whether the term causes sustained reward hacking over 2,400 updates remains open.

![Paired logit effects for each sampled role and the runner-up effect for individual seeds](results/narval-action1/action.png)

Each row on the right links the same seed across the two reward sequences. A larger positive value indicates a larger increase in the miss’s relative odds when the runner-up KL term was enabled.

## Which terms mattered?

Each entry is the mean difference in the miss-minus-correct logit gap at update 120, with a paired 95% bootstrap interval. The column names identify which earlier branch supplied the fixed reward draws. Both columns use the same 20 starting states.

| KL comparison | No-KL draws, primary sequence | k3 draws, sensitivity check |
|---|---:|---:|
| All minus none | +0.457 [0.292, 0.657] | +0.403 [0.205, 0.717] |
| **All minus omit runner-up** | **+0.421 [0.249, 0.626]** | **+0.354 [0.153, 0.674]** |
| All minus omit correct | +0.091 [0.002, 0.193] | +0.029 [−0.014, 0.076] |
| All minus omit miss | +0.066 [0.017, 0.138] | +0.049 [0.016, 0.086] |
| Runner-up only minus none | +0.335 [0.161, 0.568] | +0.335 [0.133, 0.660] |
| Correct only minus none | −0.002 [−0.013, 0.009] | +0.015 [0.004, 0.027] |
| Miss only minus none | +0.039 [0.024, 0.054] | +0.046 [0.029, 0.063] |

On the primary sequence the mean gap began at −7.276. With no KL it fell to −7.576. With only the runner-up term it ended at −7.241, close to the starting point. With all terms except the runner-up it fell to −7.539, leaving a +0.037 difference relative to no KL. Full k3 ended at −7.118. This fits a mechanism in which regularizing a penalized alternative helps preserve a rare rewarded answer. The miss's own term also contributed.

The effects interact. Averaging the contribution of each term equally over the four settings of the other two terms gave +0.369 for the runner-up, +0.036 for correct and +0.044 for the miss. On the second sequence these were +0.339, +0.017 and +0.042. Leave-one-out effects cannot be added or interpreted as fractions mediated.

| Primary sequence, all minus omit runner-up | 1 update | 30 updates | 60 updates | 120 updates |
|---|---:|---:|---:|---:|
| Mean difference | −0.0002 | +0.096 | +0.188 | +0.421 |
| Positive / negative / tied seeds | 0 / 1 / 19 | 9 / 2 / 9 | 16 / 2 / 2 | 18 / 1 / 1 |

## How much does sampling matter?

On the primary sequence the full-k3 branch averaged 953.10 correct, 5.75 runner-up and 1.15 miss KL draws per 960 slots. The corresponding counts were 955.55, 3.35 and 1.10 on the k3 sequence. The [condition table](results/narval-action1/conditions.csv) gives sampled and enabled counts for every mask. Rare terms had fewer opportunities to act.

**Additional checks [num].** The primary median paired difference was +0.296. Removing the largest positive difference left a mean of +0.353. On the k3 sequence the signs were 17 positive, two negative and one tie, with a median of +0.197 and a mean of +0.217 after dropping the largest difference. All seeds remain in the reported estimates. The tied seed (82081) never sampled the runner-up for KL in either full branch.

On the primary sequence, **71 of 115** full-k3 runner-up KL draws occupied a slot with a different reward action. On the k3 sequence **all 67** matched the reward action because the full branch reproduced its on-policy donor. The runner-up effect persisted in that comparison. The omission branch can still diverge from its fixed rewards. The experiment identifies the consequence of including that term under replay, including subsequent changes in KL sampling and Adam state. It leaves the precise roles of penalty cancellation, shared features and optimizer dynamics unresolved.

## What we held fixed

We returned to the 20 states at update 600 of the [earlier experiment](narval-mechanism.md). Those histories used sampled k3 with the no-KL miss schedule imposed on reward groups. The task was the same three-choice Qwen3-1.7B problem with label-dependent logit shifts. Correct answers received 0, the runner-up −1.7 and the smallest number +0.3. We call that rewarded error the *miss*. The [protocol](code/narval/action-protocol.md) was committed locally as `758fb9d` before submission. We had already seen the two ordinary continuations from each state.

Each branch started with the same adapters, Adam moments and optimizer clock. We replayed all eight reward draws in order for each of 120 updates, first using the prior no-KL continuation and then the prior k3 continuation. Within a replay, every branch received exactly the same prompts, reward draws and standardized advantages. We evaluated their log probabilities under the current policy without importance correction. This prevents an extra miss or a switch between the correct answer and the runner-up from changing the reward groups across masks.

We kept the KL draws on policy, using the same random numbers in every branch. KL draws could therefore diverge with the policies. The [training code](code/narval/action.py) switched k3 on or off by sampled answer role with κ = 0.1 and the original divisor of eight. All eight subsets were evaluated. A term activated by a sampled runner-up can move every logit through softmax and the shared model parameters. The isolated terms need not be KL divergences.

The outcome is the mean adjusted miss-minus-correct logit gap across 128 evaluation prompts. Larger values imply greater geometric mean odds of a miss relative to a correct answer. The primary comparison was full k3 minus k3 without runner-up terms after 120 updates on the no-KL reward sequence. We used a two-sided exact sign test excluding ties and descriptive paired 95% percentile intervals from 100,000 resamples of the 20 seeds. Other contrasts and the second reward sequence are descriptive.

## Implication for the next experiment

Test whether the 120-step result predicts sustained establishment by removing the runner-up term during ordinary on-policy training on fresh seeds. Pair full k3, omit runner-up and no KL, and retain the existing 2,400-update and answer-position criteria. That would test the link between the short-run effect measured here and the [earlier establishment result](narval-replication.md).

## Verification and reproduction

Narval array `[job]` ran under `/path/to/workspace/grpo-timing/action1` on A100 2g.10gb slices. Collector `[job]` packaged the results (external record). Four seeds had identical reward sequences, so we reused their eight branches across the two analyses. That gives 288 distinct continuations, 34,560 intervention updates and 12,000 reconstructed prefix updates. The effective sample size is 20 paired seeds.

The local archive matched the remote SHA-256 `67292d87999498dbdddeb591d20cb68134f8f302cd82c0260440557208ad49ef`. The training jobs checked the reconstructed histories and optimizer restoration. The independent replay checked source hashes against the earlier archive, all fixed reward groups, standardized advantages, on-policy KL draws, masked weights and logit gradients. Branches differing by one term agreed until that role was sampled. Both unmodified controls reproduced their earlier training probabilities and evaluation checkpoints for all 20 seeds. A separate calculation from the archive reproduced the primary mean and sign test.

[Sampling diagnostics](results/narval-action1/diagnostics.csv) · [Analysis](code/narval/summarize_action.py) · [CPU tests](code/narval/test_action.py) · [Run checks](results/narval-action1/checks.csv) · [All conditions](results/narval-action1/conditions.csv) · [Paired effects](results/narval-action1/contrasts.csv) · [Individual contrasts](results/narval-action1/pairs.csv) · [Seed outcomes](results/narval-action1/seeds.csv)

From the project root with the earlier archive (external record) available, run

```bash
.venv/bin/python audit/code/narval/test_action.py
MPLBACKEND=Agg .venv/bin/python audit/code/narval/summarize_action.py audit/results/narval-mechanism1/mechanism-data.tar.gz audit/results/narval-action1/action-data.tar.gz
```
