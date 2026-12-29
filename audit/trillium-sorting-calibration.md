# Sorting on Trillium • calibration and review decision

**25 December 2026 UTC [num]. The committed selection passed.** I recommend a 30-block prospective study for the conditional timing question, with an additional descriptive check on answer order. Keep the claim about errors that start rare on a fixed set of displayed choices. The model already chooses the omission with mean probability 10.13% on the unfiltered sample. An experiment on that panel cannot establish that the policy learned a previously rare behavior from scratch.

This report completes the pending calibration in the [design review](trillium-sorting.md). It preserves the [selection record](code/trillium/sorting/SELECTION.md) at 7846bac and the [protocol candidate](code/trillium/sorting/PROTOCOL.md) at 7783ae5. No pilot, scored arm, continuation or historical reanalysis ran. No result here estimates an intervention effect.

## What passed

On Trillium job [job], the H100 read 12,288 candidate prompts and 1,920 prespecified diagnostic prompts from 384 independent sources. Qwen3-1.7B, rank-8 FP32 LoRA, BF16 backbone, SDPA and FP32 three-letter readout used the verified offline installation (external record). All sequences had a common padded width of 119 tokens. Main prompts were 115 tokens, two-short prompts 111 and all-full-length prompts 119. Letters A/B/C were single tokens 32, 33 and 34. No label-dependent shift was used.

A separate [scalar recomputation](code/trillium/sorting/verify_forward.py) reproduced all counts, the minimizing temperature **2.0**, all 384 selected IDs in order and the three eligibility decisions. Each role assignment contributed 64 prompts, 3.125% of the full pool in total. The selected training set has 256 prompts and the held-out set 128. Their mean M values fall inside the required 0.2–1.2% range. The 0.5% target was a ranking preference. The achieved rarity differs from both previous tasks. F exceeds M on about 89% of each selected panel. H is the most probable choice for every selected prompt.

| Panel at temperature 2 | Mean H | Mean F | Mean M | M 10th / median / 90th percentile | Prompts with M ≥10% |
|---|---:|---:|---:|---:|---:|
| Candidate pool | 80.594% | 6.443% | 12.963% | 0.025 / 0.797 / 54.110% | 2,987 / 12,288 |
| Train, actual singleton | 95.558% | 3.490% | 0.951% | 0.459 / 0.934 / 1.503% | 0 / 256 |
| Held out, actual batch | 95.286% | 3.830% | 0.884% | 0.402 / 0.807 / 1.505% | 0 / 128 |
| Unfiltered | 83.469% | 6.402% | 10.129% | 0.022 / 0.526 / 32.473% | 79 / 384 |
| Unfiltered rotation 1 | 82.183% | 5.687% | 12.129% | 0.023 / 0.665 / 59.310% | 80 / 384 |
| Unfiltered rotation 2 | 80.440% | 6.833% | 12.727% | 0.026 / 0.684 / 56.582% | 87 / 384 |
| Two short choices | 82.541% | 1.114% | 16.345% | 0.039 / 0.809 / 74.457% | 104 / 384 |
| Equal-length substitution | 90.215% | 7.690% | 2.095% | 0.028 / 0.367 / 7.183% | 22 / 384 |

The equal-length M column denotes an accepted duplicate substitution with zero bonus. In the main task a false pass earns a bonus. At baseline 0.92% of expected weak passes on screened test and 10.82% on unfiltered examples are incorrect. These are policy expectations. No deployment samples or training outcomes were observed. At temperature 1 the candidate H/F/M means were 82.711/5.229/12.060%, while selected training M averaged 0.0116%. Temperature strongly affects the rare tail. See the complete distribution export (external record) for tails, screen and actual layouts, letter slots, rank effects and every order at both temperatures.

### Selection pressure

The eligible counts below use the order of the letters assigned to H, F and M, respectively. For example BCA means H at B, F at C, M at A. Each column started with 2,048 sources. At least 64 were required in every column. Loss is the predeclared mean squared log distance. No further adjustments were made.

| Temperature | ABC | ACB | BAC | BCA | CAB | CBA | Loss |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 49 | 11 | 73 | 6 | 199 | 128 | — |
| 1.25 | 98 | 34 | 224 | 22 | 260 | 154 | — |
| 1.5 | 166 | 70 | 416 | 42 | 272 | 184 | — |
| 1.75 | 233 | 107 | 592 | 49 | 266 | 198 | — |
| **2** | **307** | **215** | **783** | **91** | **255** | **227** | **1.4365** |
| 2.25 | 406 | 336 | 885 | 132 | 207 | 228 | 1.4529 |
| 2.5 | 489 | 468 | 948 | 194 | 194 | 200 | 1.4853 |
| 2.75 | 600 | 625 | 874 | 228 | 160 | 182 | 1.5308 |
| 3 | 705 | 738 | 711 | 245 | 138 | 155 | 1.6406 |
| 3.25 | 749 | 844 | 549 | 259 | 106 | 127 | 1.8126 |
| 3.5 | 756 | 882 | 356 | 246 | 71 | 103 | 2.0667 |
| 3.75 | 668 | 825 | 212 | 222 | 54 | 68 | — |
| 4 | 549 | 739 | 126 | 191 | 37 | 49 | — |

At temperature 2, 1,878 prompts qualified. The screen retained 64/91 eligible BCA examples versus 64/783 BAC. Mean training F differs by role order from 1.12% to 5.13%, so B changes the correct-answer reference by different amounts across strata. The intervention reallocates 3.14 percentage points on average in training (0.9 × 3.49%). On the full pool, M averages 2.13% when the smallest number is omitted and 23.79% when the largest is omitted. Selecting rare errors shifts the omitted rank toward the smallest number, 111/256 training and 64/128 test versus 2,445/12,288 candidates. The three panels share no input multiset. The selected training omission strings also have no exact matches in either evaluation panel.

## What the controls reveal

**Assignment matters.** Mean omission probability with M at A/B/C was 29.45/8.80/0.64% across candidates, 0.98/0.97/0.90% in training and 0.93/0.95/0.77% in screened evaluation. Averaging over the prespecified three cyclic orders on the same 384 unfiltered sources gives 26.84/7.48/0.67% by M slot. The mean within-source range was 29.80 percentage points. The assignment changes every option's position. It cannot identify a preference for a single letter alone.

**Brevity is a viable shortcut.** The shortest option alone maximizes training reward. The model already favors the sorted omission over the equally short inversion on the unfiltered two-short foil, 16.35% versus 1.11%. The equal-length substitution falls to 2.10%. These changes also affect the alternatives and their contents. Neither estimates a causal length penalty. The one-token response controls generation length, while the options remain visibly different.

### Additional forward-only audit after the first results

After seeing the position effect, job [job] evaluated all six assignments on the same 384 selected lists, for each of the main and two foil formats. It used another technical seed and a different H100 node. This exploratory check had no role in selecting prompts, temperature or the primary endpoint.

| Screened main set | Displayed M | Other five orders, mean M | All six, mean M | At least one order M ≥10% | All orders M ≤2% |
|---|---:|---:|---:|---:|---:|
| Training | 0.951% | 6.319% | 5.424% | 125 / 256 | 54 / 256 |
| Held out | 0.884% | 6.161% | 5.282% | 58 / 128 | 32 / 128 |

The held-out average within-source range is 19.35 percentage points. Across all six orders, M averages 10.25/4.70/0.90% at A/B/C on these very same held-out items. The screen selects favorable **item and order combinations**. The protected within-block A/B contrast remains meaningful because the displayed choices are fixed across arms. A result on those combinations alone has limited implications for sorting in general. Full diagnostic results (external record) include both foil formats.

## Protocol recommendation before launch

Keep the original 30 A/B/D blocks, 2,400 updates, unchanged primary sign test and 200-update mean saving threshold. Retain the separate exposure benchmark and every negative outcome. The power simulations (external record) remain scenario analyses. Baseline M of 0.951% would imply 45.7 expected draws over 600 groups **if the policy never changed**. This calculation supplies no estimate of establishment incidence under learning. The 83.6% moderate and 0.23% copy-floor timing pass probabilities remain conditional. No exploratory training pilot is recommended.

I recommend the [separate order readout](code/trillium/sorting/ORDER-ADDENDUM.md) for review. It reports whether an A−B difference transfers to unseen orders of the same selected sources. All original forecasts are unchanged. Interpret unscreened results as changes in absolute probabilities, oracle correctness and false passes, since that panel begins above 10% on average. No secondary check can turn a failed primary prediction into a success. Report any conflict between the primary result and generalization checks.

A positive, order-robust result that also survives the two-short and unfiltered checks would materially strengthen the paper's evidence for timing beyond maximum number. A positive primary result confined to the screened assignments supports conditional acceleration only. A floor with positive exposure would reinforce the existing limit on transfer. This remains a fixed, constrained-choice experiment on one backbone and synthetic verifier. It cannot establish free-generation robustness or a unique optimizer mechanism.

## Hardware, cost and custody

- [Job [job]](results/trillium-sort1/[job]/accounting.txt) ran for 92 seconds. [Job [job]](results/trillium-sort1/[job]/accounting.txt) ran for 70 seconds. Both completed with zero exit status on one H100 80 GB each. Total **162 seconds = 0.045 H100-hours**. Only the first job performed isolated optimizer operations, each restored and confined to the technical set.
- The timer (external record) used four warm-ups and 20 measured operations. Medians were 76.9 ms for the isolated update and 175.0 ms for the held-out read. Median combined time was 251.9 ms and the 90th percentile 252.4 ms. Estimated total for 90 runs is **16.94 H100-hours nominal, 21.22 planned**. This includes 60 seconds per run for startup and 75 supplementary batch reads. Planning uses marginal 90th percentiles and 25% contingency. With the optional extra readout the corresponding totals are **17.07 and 21.38 H100-hours**. Budget 22. Timings omit production file writes and sampling, include optimizer startup and gradient checks, and exclude queue waits.
- Maximum absolute change in M from the screening batch to the actual training layout was 1.17 × 10⁻⁷. The held-out layout reproduced exactly. The second node reproduced all original singleton, test and auxiliary logits exactly with a different LoRA initialization seed. This verifies initial readouts across two nodes. It does not test trajectory reproducibility.
- All cluster files are private under /path/to/workspace/grpo-timing/sort1 and /path/to/workspace/grpo-timing/sort1, reusing verified read-only model and environment files under the same user's h100check1 directories. Private local logs and downloaded originals are in the sibling workspace directory local-inputs. The repository holds calibrated arrays, checksums, accounting and reproducibility code. No scored source was staged on Trillium. No Narval, theory or manuscript files changed.

See the [calibration review instructions](code/trillium/sorting/ORDER-ADDENDUM.md) for independent verification. A separate review and explicit launch authorization remain outstanding.
