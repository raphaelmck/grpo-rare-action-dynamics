# 03 · Empirical reproduction from raw archives

The reproduction ran on CPU only, using independent code in `code/`. Archives were extracted to a scratch directory and checked by SHA-256 against the reports.

The interpreter was `.venv/bin/python -I` (numpy 2.5.5, scipy 1.18.1). Bootstrap intervals use 100,000 whole-block resamples with my own seeds, so their endpoints differ from the manuscript's in the third significant figure. Point estimates match exactly.

## 1. Historical 2,400-update studies (Tables 1–2, Figure 3) · `code/historical.py`

Each archive holds runs `results/<4·block+arm>/{run.json, prompts.json, panel.f32}` for arms A, B, C and D. I recomputed every quantity from the per-step histories and the FP32 per-prompt panels.

| A − B | Number (mine) | Manuscript | Copy (mine) | Manuscript |
|---|---|---|---|---|
| Expected draws E through 600 | 1.6339 [1.121, 2.159], 16 positive | 1.634 [1.127, 2.159], 16 | 1.8321 [1.119, 2.640], 19 | 1.832 [1.121, 2.637], 19 |
| Standardized reward input W | .4646 [.320, .612] | .465 | .5203 [.315, .752] | .520 |
| Net miss coefficient | .4442 | .444 | .4974 | .497 |
| Net competitor coefficient | 1.4911 [.978, 2.021] | 1.491 [.981, 2.027] | −.5056 [−1.206, .129] | −.506 [−1.204, .127] |
| Sampled net competitor | 1.4709 [1.145, 1.798] | 1.471 [1.144, 1.804] | −.2111 [−.439, .020] | −.211 [−.442, .019] |
| Capped time saved | 523.05 [322.65, 728.90] | 523.05 [322.45, 729.20] | 69.45 [0, 204.65] | 69.45 [0, 204.65] |
| Events, A vs B | 17 vs 3 | 17/20 vs 3/20 | 2 vs 0 | 2/20 vs 0/20 |
| Jointly censored pairs | 3 | — | 18 | 18 |
| Mean y gap at 600 | .8535 [.707, 1.005] | .853 | .4148 [.202, .662] | .415 |

- Number − copy y-gap difference at 600: .4386 [.154, .704], against .439 [.156, .701].
- Arm values for A, B, C and D (E, realized draws, capped T, events, strict events, first event) all match Table 2.
- First confirmation: number update 917 (A); B 1,731; C 1,707; D 1,793.
- Confirmation times from the FP32 panel and from the logged means agree in all 160 runs (largest panel-versus-logged gap 1.87·10⁻⁷).

**Verdict: PASS, exact.**

## 2. Fresh 600-update measurement study (§4, App. C) · `code/measurement_repro.py`, `code/measurement_stats.py`

### Integrity checks (all pass)
- 80 runs (20 blocks × {number, copy} × {A, B}) with 600 updates each.
- **Pairing.** Prompt indices and draw uniforms are identical across all four cells of every block.
- **Randomized-time matrix.** It regenerates exactly as `default_rng(260121).integers(1, 101, (20, 6)) + 100·col`, which gives the 480 states.
- **693 natural mixed-miss groups.** Each has a probe, and its full branch reproduces the parent's held-out y exactly (max gap 0).
- **Deletion branch.** In every deletion branch r_M = 0, while r_M in the full branch matches the count formula to 10⁻⁹.
- **KL.** Sampled KL is identical between branches.
- **Strata weights.** Weights match the multinomial count law (relative error < 10⁻⁹).
- **No events.** No run established; the largest mean m by update 600 was .006.

### Principal results

| A − B (fresh) | Number | Copy | Manuscript |
|---|---|---|---|
| E | 1.946 [1.607, 2.318] | 1.567 [.928, 2.205] | identical |
| W | .542 | .443 | identical |
| Net miss coefficient | .518 | .423 | identical |
| Conditional competitor coefficient | .904 [.44, 1.37] | −.146 [−.66, .39] | identical |
| Sampled competitor coefficient | 1.034 | +.193 [−.22, .60] | identical |
| Realized immediate effect, held-out y | −.0199 [−.101, .055] | −.0071 [−.061, .050] | −.020, −.007 |
| Remaining movement, held-out y | 1.003 [.79, 1.22] | .545 [.32, .82] | identical |
| Total Δy | .983 [.78, 1.20] | .538 [.32, .83] | identical |
| Canonical conditional effect, held-out y | .042 [−.036, .113] | −.001 | identical |
| Per-cell realized effect, held-out y (A, B) | .092, .112 | .082, .089 | identical |
| Task difference in A−B Δy | .445 [.18, .71] | | .445 [.184, .707] |

The probability-scale entries (−.0108, .0857 and .0749 on number) also match.

### Five frozen scores

| Test | Mine | Decision |
|---|---|---|
| R | .6935 [.653, .735]; .2826 [.214, .355] | PASS |
| Q | .6323 [−4.11, 5.67], 6,172 negative-denominator resamples; .5734 [.277, 2.33], 702 | FAIL. The negative-resample counts depend on the seed; the manuscript has 6,238 and 705. |
| Adaptive vs. residual | fixed projection .018187; adaptive .001449; residual .022059 | FAIL |
| Local bᵀb | copy/number = .8522 (cutoff .85) | FAIL |
| Pure 7H/1M held-out | copy/number = .7600 (cutoff .75) | FAIL |

- Geometry split (number − copy): residual +14,937, aligned −11,374, full +3,563 [−3,732, 10,358].
- Mean λ (P\*): .585 and .784.

**Verdict: PASS.** Every reported number recomputes from the raw archive.

## 3. Code review (role mapping through evaluation)

Files reviewed: `audit/code/narval/measurement.py`, `anchor.py`, `pilot.py`, `calibrate.py`, `measure_math.py`, `reference_switch.py` and `summarize_switch.py`.

| Item | Finding |
|---|---|
| Role mapping | `order[index]` gathers letter logits into role order (H, F, M) per prompt; `read()` returns (x, y, m) in role order. Checked against `prompts.json` `role_to_letter`. Correct. |
| Sampling | Ordered inverse CDF on float64 cumulative probabilities, with shared uniforms from `random.Random(seed+2)` and prompts from `seed+1`. Correct and identical across arms. |
| Standardized rewards | (r − mean)/(sample SD with ddof 1 + 10⁻⁴); constant groups set to zero. Matches the manuscript and my enumeration. |
| Reference transformation | `log_reference` moves .9f to H in log space from the archived initial logits, without recentering. B = (h + .9f, .1f, m). Correct. |
| k3 loss and sign | `.1*(expm1(diff) - diff).mean()` with diff = log q − log p on sampled roles. Its gradient matches d_l and k_l. Descent sign is correct. |
| Miss deletion | Adds `(adv*(draws==j)).mean().detach()*(z[j]-z[0])` to the descent loss, which removes exactly r_M b. Verified against r_M = 0 in the archived branch. |
| Temperature and shifts | Scores = (last hidden · head rows)/T. `sweep_adjustment` tilts miss against correct while conserving their log-sum-exp, so the runner-up probability is unchanged and initial miss/correct odds are multiplied by 4.5954. Correct. |
| AdamW restoration | Branches deep-copy the optimizer state and RNG and recompute moments in both branches. A shadow FP64 AdamW (`measure_math.py`) matches PyTorch to 4.8·10⁻⁷ in projection. Correct. |
| Horizon and evaluation | Post-update held-out mean m. The 20-step streak (≥ .10) is computed in FP64 from FP32 panel probabilities. My `confirmation()` agrees in all 160 historical runs. |
| Gradient reconstruction | The largest relative discrepancy between reconstructed and direct-backward parameter gradients is 8.4% (median 2.25%), which is why the paper adds the direct correction u. The projected-step error is at most .0107. |
| Switch analysis (frozen code) | `summarize_switch.py` scores events after update 600 from the *anchor-convention* panel (`anchor_panel`, FP32 log-softmax then exp, FP64 mean) and keeps the measurement-convention events as a check. This endpoint substitution is pre-specified in the protocol and acceptable, but see `06-switch-design-review.md` on threshold-near BF16 sensitivity. |

**No implementation errors found.** The one discrepancy (the delayed-Adam √1.999 slip) is in the text, not the code.

## 4. Statistical issues found during reproduction

1. **Winner's curse on the competitor channel.** The historical number − copy difference in net competitor coefficient (1.997 [1.170, 2.866]) was emphasized after the copy result was known. In the fresh study it is 1.050. On copy, the sampled competitor coefficient flips sign (−.211 → +.193). The task-difference *direction* replicated, but at about half the size, as expected for a statistic selected after the fact.
2. **The copy incidence interval rests on two discordant pairs.** A gained 2 events, with 0 discordances against A. The exact McNemar p is .50. The interval [0, 25] percentage points is a bootstrap artifact of the two pairs and should not be read as evidence of any effect.
3. **One event carries the copy time saving.** 1,315 of the 1,389 updates saved come from a single block, as disclosed. Leave-one-out drops the mean saving to about 3.9 updates.
4. **Independence assumptions.** Historical tasks use independent blocks and are resampled independently. Fresh blocks match both tasks and are resampled jointly. The manuscript states this correctly. Resampling the fresh tasks independently would widen task-difference intervals slightly. The ratio-of-means R intervals assume block exchangeability, which is reasonable.
5. **Reused controls.** The 20 measurement number parents (A and B) will be reused as the switch prefixes. No reported analysis double-counts them yet. A combined analysis of measurement and switch results must treat the shared 0–600 prefix as one sample, not two.
6. **Multiplicity.** The manuscript reports dozens of descriptive intervals without adjustment and says so. The only confirmatory items are the frozen pass/fail criteria. Of these:
   - the number timing intervention passed;
   - the copy timing failed;
   - the B–C closeness test passed on number and failed on copy;
   - the 7H/1F reference ratio test failed on both tasks;
   - 1 of 5 measurement scores passed.

   That is about 3 passes out of 11 scored forecasts. The paper reports all of them, which is commendable. The main-text emphasis still rests on the passing number intervention.
7. **Selection.** The number task's role shifts (multiplier 4.5954) and target probability came from an exploratory sweep. The copy task was screened. The manuscript discloses both. Selection limits generality, not internal validity.
8. **Censoring.** At 2,400 updates, 18 of 20 copy pairs are jointly censored. Copy time contrasts are therefore nearly uninformative, as the paper says.
