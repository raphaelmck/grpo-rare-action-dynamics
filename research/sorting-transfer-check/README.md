# Does the three-digit sorting effect transfer?

**[num] Exploratory local check.** The original reference A yielded lower accepted-error odds on average than proportional reference P in this generative setting. The planned directional comparison was inconclusive. The reversal also appears on inputs sampled during training, which weakens the idea that the only difficulty is generalizing to new targets.

## Design

[Plan before outcomes](PLAN.md) · [Original pipeline](../generative-grpo/README.md) · [Numerical summaries](estimates.txt) · [Paired readouts](paired.csv) · [Target readouts](by_target.csv)

This study excluded the four pilot digit sets. Of the 116 remaining distinct-digit sets, 64 were available to training and 52 were held out. Another 64 displays present the training targets in a different order. No filtering by model probabilities. Each of 30 fresh matched training streams samples 100 prompts with replacement and generates eight three-digit strings per step. On average 50.47 distinct training prompts appeared in a stream.

Qwen3-1.7B supplies frozen prefix features to a trainable projected head. All ten digits are available at each step. For each prompt P multiplies the sequence probabilities of rejected unsorted strings by 0.1 and scales every accepted string proportionally. This preserves reference odds of accepted errors M against the correct string H. The trained loss uses tokenwise sampled k3. Correct and incorrectly accepted strings earn 0 and rejected ones earn −1.7. Evaluation sums over all 1,000 strings. These are generated strings of fixed length. Changes relative to the letter study include representation, policy parameters, reference construction and optimization settings. This comparison cannot isolate which change matters.

## Results at 100 updates

A minus P, with mean within-prompt log(M/H) differences and paired 95% percentile intervals over 20,000 resampled streams. The p-value tests relative frequencies of positive and negative paired differences. These are separate questions about the 30 streams, conditional on one panel and one original feature projection.

| Panel | Mean log ratio difference [95% interval] | Positive blocks | Mean M difference in percentage points |
|---|---:|---:|---:|
| Unseen 52, planned comparison | −0.116 [−0.185, −0.050] | 11/30 | −0.351 |
| Training pool 64 | −0.098 [−0.146, −0.050] | 7/30 | −0.215 |
| Reordered 64 | −0.084 [−0.130, −0.037] | 8/30 | −0.264 |

The exact two-sided sign test on the unseen panel gave p = .20049, with zero ties. The mean error probabilities were 1.642% initially, 3.451% under A and 3.802% under P. On 47/52 unseen inputs the seed-averaged log-odds difference was nonpositive. Dropping any single target yielded a mean log-odds difference between −0.119 and −0.112. The 52 inputs share trained models and are not independent replications.

The raw expected local gradient predicted positive same-input log-odds movement on 62/64 training prompts. The mean slope there was +0.0374 per learning-rate unit. Averaging gradients across the training pool and measuring their effect on unseen prompts gave a much smaller +0.00267. Neither quantity predicts a finite Adam update. Exact flat A and zero-KL placebos passed. Under flat rewards the unseen mean contrast was −0.215. Penalizing both kinds of errors gave +0.019 [−0.023, +0.062].

## Post hoc checks

* [Projection sensitivity](geometry.txt). Repeated with five further 64-dimensional projections sharing all other inputs and streams. Unseen mean contrasts were negative for all six projections (−0.141 to −0.040), as were averages over each stream's actually visited training inputs (−0.148 to −0.044). These checks share a split and streams. Do not combine their p-values or count them as six independent studies.
* [KL sampling diagnostic](diagnostic.txt). With rewards still sampled, first averaged the KL update over actions at visited prefixes, then over all on-policy prefixes and actions for the scheduled prompt. The latter changed the unseen contrast from −0.116 to −0.039. The paired change was +0.077 [−0.006, +0.165]. This leaves the role of KL sampling unresolved. Under flat rewards alone the fully averaged KL update still gave −0.055 [−0.076, −0.035]. The expectation averages the detached sampled update at a given policy, without differentiating visit probabilities.

## Reproduction

Run in a fresh sibling directory at the same depth with copies of these scripts and plan. Use the existing offline extraction interpreter with Torch and Transformers as described by the original pipeline. The environment variable QPY should point to that interpreter. The project interpreter runs the other scripts. No packages or shared caches need to change. Keep the model and intermediate outputs private.

```bash
set -eu
source env.sh
shasum -a 256 -c frozen.sha256
"$QPY" -B panel.py > private/panel.log 2>private/panel.time
bash fit.sh
../../.venv/bin/python -B mechanism.py > diagnostic.txt
../../.venv/bin/python -B geometry.py > geometry.txt
```

The design and split were fixed before starting inference. The fit and evaluation scripts were written while extracting features, before training. The diagnostic and projection checks were added after seeing outcomes. This was a local exploratory check without independent registration. No cluster job, GPU training, or access to the factorial outcomes was involved.
