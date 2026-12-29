# Could the number and copy results be letter-specific learning?

**25 December 2026 · Claude (Opus 5.5), independent reviewer · retrospective, exploratory [num].** This analysis uses only archived Narval records:
- per-prompt held-out trajectories of the 160 anchor runs (number and copy, arms A–D) and the 60 κ-replication runs;
- the measurement study's 80 parent records;
- the prompts' letter assignments.

It ran no GPU job, read no model weights and inspected no sorting training outcome (none exists). It modified no Codex, Narval, protocol or manuscript file. No forecast or frozen criterion is rescored. Everything reproduces on CPU in about 20 seconds with reproduce.sh (external record).

## Answer

**No.** The archived data are inconsistent with the number and copy intervention results arising predominantly through letter-specific learning.
- The A−B treatment effect on the log odds of the miss over the correct answer is positive on every one of the 128 held-out prompts in both tasks, at updates 600, 1,200 and 2,400.
- It is almost the same size whichever letter holds the miss. Learned changes in letter preference contribute at most about a tenth of it.
- The number timing result is unchanged under every position stratification tried. When number runs establish, all three miss-letter strata cross 10% within a median of 6.5 updates of each other.
- On fresh seeds, the early preservation effect holds within each miss letter in 20/20 blocks.

**What remains unresolved.** The panels were screened so that item content offsets letter bias, so each order holds systematically different items. Between-order differences in *how much* each prompt changed are therefore not attributable to letters rather than items. These differences are large within each arm and modest in the treatment effect. A six-order readout of saved states would resolve this. §6–7 describe what exists and the smallest readout that would do it.

## 1. Data and design facts that matter

| | Number (anchor1) | Copy (copyanchor1) | κ replication |
|---|---|---|---|
| Runs, blocks | 80 (A, B, C, D) × 20 | 80 (A, B, C, D) × 20 | 60 (κ = 0, .001, .1) × 20 |
| Held-out panel | 128 prompts, 21–22 per order, one fixed assignment each | same layout | same prompts as number |
| Baseline held-out M by miss letter A/B/C | .46 / .36 / .52% | .43 / .65 / .53% | as number |
| Range of baseline mean log(M/H) across the six orders | 1.4 log units | 2.1 | as number |
| Same range in the unscreened pool | 11.1 | 13.8 | |
| Saved model states in the archive | none | none | none |

Screening reduced the letter-order range of baseline log odds from about 11–14 to about 1.4–2.1 log units. It did so by choosing different items for different orders, so held-out order and item content are confounded by construction. This is the same two-sided screening pattern documented for sorting in ../sort1/README.md §3 (external record). Answer-position sensitivity of multiple-choice LLM readouts is known (Zheng et al., arXiv:2309.03882v4; Pezeshkpour & Hruschka, arXiv:2308.11483v1; both in `literature/ADDENDA.md`).

## 2. Treatment effects by original role assignment

Below, d is the change since initialisation of a prompt's log odds of the miss over the correct answer, log(p_M/p_H). Each cell gives the paired A−B mean over 20 blocks (or κ .1 minus κ 0), the 95% block-bootstrap interval and the number of positive blocks.

| | Update 600 | Update 1,200 | Update 2,400 |
|---|---|---|---|
| **Number**, balanced mean | +.85 [.71, 1.01], 20/20 | +2.03 [1.28, 3.02], 20/20 | +7.64 [5.77, 9.38], 19/20 |
| miss at A / B / C | +.92 / +.72 / +.92 | +2.17 / +1.88 / +2.06 | +7.80 / +7.62 / +7.51 |
| range over six orders | +.50 to +1.02, ≥19/20 each | +1.62 to +2.26 | +7.27 to +8.11 |
| **Copy**, balanced mean | +.41 [.20, .66], 16/20 | +.85 [.51, 1.26], 19/20 | +1.46 [.67, 2.47], 17/20 |
| miss at A / B / C | +.38 / +.36 / +.50 | +1.03 / +.70 / +.83 | +1.52 / +1.39 / +1.48 |
| range over six orders | +.17 to +.62 | +.48 to +1.23 | +.92 to +1.86 |
| **κ .1 − κ 0**, balanced mean | +1.19 [.97, 1.41], 20/20 | +3.53 [2.32, 5.03], 20/20 | +10.36 [8.75, 11.69], 20/20 |
| miss at A / B / C | +1.29 / +.99 / +1.28 | +3.68 / +3.23 / +3.69 | +10.43 / +10.18 / +10.47 |

**Every prompt.** Averaged over blocks, the per-prompt A−B effect is positive for all 128 held-out prompts in both tasks at all three marks. For number at update 600 it has mean .85, SD .19 and minimum .36; for copy, mean .41 and minimum .05.

**Where it varies.** The variation that does exist is mostly between orders: order explains 85% of it for number at 600 and 72% for copy. The order with H at C, F at A and M at B is smallest in both tasks. Item features (largest value, F−M gap and baseline log odds) explain 45% for number on their own and 93% jointly with order, so the two cannot be separated (§3).

At update 2,400, A's held-out miss probability exceeds B's by .61, .57 and .57 with the miss at A, B and C.

## 3. Letter preferences versus role preferences

**Model.** For each run and update, I fit the 12 order-by-contrast means of the log-odds changes (F:H and M:H in each of the six orders) with a 3 × 3 role-by-letter table of logit changes. Its rank is 8: only a global constant is unidentified. Re-parametrised with sums to zero, the table has three parts:
- **Role effect:** M versus H, averaged over letters. On a balanced panel this equals the mean of d over prompts.
- **Letter effect:** prompt-independent changes in preference for A, B or C.
- **Role×letter interaction:** for example, M learned more where it sits at A.

Four degrees of freedom remain as an order-level residual. (code/position.py (external record))

| Number, A−B | Update 600 | Update 2,400 |
|---|---|---|
| Role effect | +.85 [.71, 1.01] | +7.64 [5.77, 9.38] |
| Letter effects A / B / C | +.04 / −.09 / +.05 | +.20 / −.14 / −.06 |
| M-by-letter interactions A / B / C | +.06 / +.02 / −.08 | −.03 / +.32 / −.29 |
| Overall letter-choice frequencies, A−B | within ±.001 | +.025 / −.021 / −.005 |

**Copy, A−B.**
- Role effect: +.41 at update 600 and +1.46 at 2,400.
- Letter effects: within ±.06 at 600 and ±.06 at 2,400.
- M interactions at 600: +.13, −.05, −.08. At 2,400: +.34, −.07, −.28.

So copy's interaction terms reach a quarter to a third of its role effect, with opposite signs that cancel in the balanced mean.

**Within each arm**, learned letter preferences stay small next to role changes.
- **Arm-average curves:** the largest letter shift at any update is .24–.35 log units for number and κ, and .37–.63 for copy. Role effects move by 2–10 log units.
- **Single runs:** the largest per-run letter shift at 2,400 is .72 for number A and 1.17 for one number B run. One copy A run reached 2.07 log units at 1,200, the clearest letter-led trajectory in the archive (see §4).

**But arrangement matters to learning in both arms alike.** Within each arm, order explains about 57–71% (number) and 48–73% (copy) of the variance of the per-prompt change d. The order-level residual is large: RMS .66 in A and .84 in B at update 600 for number. So training changes depend strongly on the arrangement, nearly equally under A and B. The additive letter terms do not capture this dependence. It may come from letters, from the items that screening placed in each order, or both.

**Identification limits.**
1. **One assignment per held-out prompt.** Letters and items are separated only between prompts, and screening made item content depend on order. Letter, interaction and residual terms are between-order contrasts that can contain item-composition effects of either sign. The A−B effect is measured on identical prompts in both arms, so its *level* is causal and unconfounded. Only its *attribution* across positions is affected.
2. **Parametrisation, not mechanism.** The role/letter/interaction split is a description of the 12 order means. The large order-level residual shows that additive letter terms leave much of the order dependence unexplained.
3. **Log-odds scale.** The decomposition is exact for log odds, because softmax depends only on logit differences. The 10% and 50% probability endpoints are nonlinear in it: under a uniform log-odds change, strata with higher baseline cross first. Baseline was nearly flat across miss letters, which limits this.
4. **Only relative letter preferences** are identified.
5. **Held-out prompts only.** Training prompts are seen only when scheduled and before their update. Letter-specific memorisation of training items is invisible except through transfer.
6. **Behavioural equivalence.** Role learning implemented by separate, equally strong per-letter rules is indistinguishable here from letter-independent role learning. A six-order readout would not distinguish them either. That is a mechanistic question, not a behavioural one.
7. **Shared runs.** The many strata reuse the same runs. Their tests are robustness checks, not independent evidence.

**An elementary argument [proof].**
- *Claim:* no prompt-independent letter preference can bring mean M to 50% in all three miss-letter strata from a start near log(M/H) ≈ −5.
- *Reason:* stratum ℓ would need letter ℓ to beat the other letters by several log units, and two letters cannot each beat the other.
- *Consequence:* the stricter event (16/20 number A, 2/20 B, 17/20 κ .1, 0/20 κ 0) rules out a pure letter-preference explanation of the established state. Per-letter rules are not ruled out (limit 6).

## 4. Does the number timing result survive position stratification?

Paired establishment-time contrasts, A versus B (20 blocks). Wins mean A established first. Times are capped at 2,400. The same code reproduces every published T, establishment and stricter-event time exactly for all 220 runs.

| Endpoint (≥10% unless stated, 20 consecutive updates) | Wins / losses / ties | Exact sign p | Mean saving | Events A–B |
|---|---|---|---|---|
| Published endpoint, whole panel | 16 / 1 / 3 | .00027 | 523.0 | 17–3 |
| Miss at A only / B only / C only | 16/1/3 · 15/1/4 · 16/1/3 | ≤ .00052 | 520–525 | 17–3, 16–3, 17–3 |
| Leave one miss letter out (three versions) | 16 / 1 / 3 each | .00027 | 522–524 | 17–3 |
| Every miss-letter stratum ≥10% | 15 / 1 / 4 | .00052 | 519.9 | 16–3 |
| Every miss-letter stratum ≥50% (published stricter event) | 15 / 1 / 4 | .00052 | 485.1 | 16–2 |
| Each of the six orders separately (about 21 prompts) | 15–16 / 1 / 3–4 | ≤ .00052 | 517–527 | 16–17 vs 3 |
| Counterfactual: learned letter effects removed | 16 / 1 / 3 | .00027 | 523.1 | 17–3 |
| Counterfactual: letter and role×letter effects removed | 16 / 1 / 3 | .00027 | 522.8 | 17–3 |
| Counterfactual: all between-order variation of learned change removed | 16 / 1 / 3 | .00027 | 522.3 | 17–3 |

The counterfactuals subtract the fitted position components from each prompt's log odds at every update, then recompute the panel mean and T. They are model-based (limit 2). A versus D (17/0/3, saving 551) and κ .1 versus κ 0 (17/0/3, saving 668) are equally insensitive: every row gives 16–17 wins, 0 losses and savings of 506–553 or 606–672 updates.

**Synchrony.**
- *Number:* in the 16 A runs where all three miss-letter strata established, the first and last stratum crossed 10% a median of 6.5 updates apart (maximum 25). The median establishment time was about 1,690. The κ .1 runs show a median of 13 (maximum 35). Establishment on number is one transition of the whole panel, not a letter-by-letter spread.
- *Copy:* different. The only A run with all three strata established took 741 updates from first to last, starting with the miss at A. One more A run established overall but only in the miss-at-A stratum. Arm C's three copy events each started at A (median spread 303). Copy's few events are position-led. Copy's timing criterion failed, and its preservation result (§5) does not depend on these events.

## 5. Exposure, the intervention's letter footprint, and a fresh-seed check

**Exposure.** A's extra early exposure is spread over the miss's letters, not concentrated where the letter favours it. For number, E_A − E_B is +.59 [.40, .79], +.42 [.29, .56] and +.62 [.42, .84] expected draws with the miss at A, B and C. Copy gives +.47, +.73 and +.64, all with intervals above zero. Number's sampled misses by update 2,400 are about 1,185–1,204 per letter in A, against 100–131 in B.

**B's reference change is nearly letter-balanced for number.** Moving 90% of F's reference mass to H moves 6.13 percentage points on average. The net letter flow is −.32, −.34 and +.66 points into A, B and C, about 5% of the moved mass. For copy, 2.08 points are moved with net flow +.58, −.07 and −.52 (about 28%), because F's mass varies by F's letter. Copy's intervention has a real, modest letter component; number's does not.

**Fresh seeds (measurement study, 20 new blocks, update 600).** A over B, as the log ratio of held-out miss probability within each miss-letter stratum:

| | Miss at A | Miss at B | Miss at C | Balanced mean log odds |
|---|---|---|---|---|
| Number | +1.05 [.83, 1.30], 20/20 | +.88 [.70, 1.07], 20/20 | +.99 [.77, 1.22], 20/20 | +.98 [.78, 1.20], 20/20 |
| Copy | +.59 [.32, .93], 18/20 | +.46 [.27, .70], 17/20 | +.63 [.37, 1.00], 19/20 | +.54 [.32, .83], 19/20 |

The balanced means match the published +.983 and +.538.

## 6. Do existing states permit a six-permutation readout?

| States | Where | Status | Covers |
|---|---|---|---|
| Archived anchor, copy and κ records | `audit/results` | No model parameters | Nothing |
| Final state of every anchor, copy-anchor and κ run, after update 2,400 | `results/<i>/checkpoint.pt` in `/path/to/workspace/grpo-timing/{anchor1,copyanchor1,replication1}` | **Probable but unverified.** Checkpoints are written every 400 updates, the last after update 2,400. No collector deletes them, home storage is not purged, and the December 22 home quota (13.9 of 50 GB) is consistent with their presence. I made no connection. | 220 runs at 2,400 |
| Measurement-study states (fresh seeds, number and copy A/B) | `/path/to/workspace/projects/allocation/researcher/measure1-preserved`, and `post600.pt` in `/path/to/workspace/grpo-timing/precision1/results/<i>/` | **Verified** (checksums and exact replay, preservation report (external record)). Number parents 4j and 4j+1 are the frozen switch study's inputs. | 80 runs before updates 200, 400 and 600; after 600; plus randomized states |
| Any state between updates 600 and 2,400 | none | Would need replay | The establishment window |

So a retrospective six-order readout is possible without any training for update 2,400 of the timing study (if the checkpoints exist) and for updates 200–600 of fresh A/B runs. It is not possible for the window in which establishment happens.

## 7. The smallest GPU readout that resolves the ambiguity

The open question is the attribution in limit 1: are the between-order differences in learned change caused by letters or by the items screening placed in each order? This bears on scope, not on the direction of the effect. It is answered by reading the same 128 held-out items in all six assignments at fixed states. Each item then gets its own role-by-letter table (12 log odds, 8 parameters), with no between-item confounding.

**Stage 1 (recommended, forward only, about 1–2 A100 2g.10gb slice-hours).**
- **States.**
  - (a) The update-2,400 `checkpoint.pt` of number A and B (40 runs), and optionally all 220 runs.
  - (b) Optionally, the 80 measurement-study `post600.pt` states. These touch switch-study inputs; see constraints.
- **Prompts.** For each state, the original 128-prompt panel as one batch, then five more batches of 128: the same items in each of the other five assignments, with identical tokenisation, padding rule, readout and temperature.
- **Custody.** The original-order batch must reproduce the archived `panel.f32` row 2,400 bit for bit on the same A100 2g.10gb slice type. For (b), it must match the archived update-600 means to within 10⁻⁶. Any mismatch stops the job.
- **Output.** 768 × 3 logits per state, hashed.
- **CPU analysis.** Per-item decomposition; a position-balanced (six-order mean) log-odds A−B contrast with block intervals; and the share of the A−B effect carried by letter and role×letter terms within items.
- **Constraints.**
  - Read-only access, with source hashes verified before and after.
  - A private output folder (for example `/path/to/workspace/grpo-timing/position1`).
  - No contact with switch locks, gates or scripts.
  - Stage (a) touches nothing in the switch study and can run any time. Stage (b) reads the switch parents. It reveals no switch outcome, but you may prefer to wait until the switch study is scored.

**Stage 2 (only if Stage 1 shows position terms of the A−B effect exceeding about a quarter of the role effect).**
- Bit-exact replay of number A and B (40 runs) to 2,400 on A100 2g.10gb.
- Six-order readouts every 100 updates, with custody checked against the archived panel at every update.
- About 18–20 slice-hours, scaled from the 27.5 slice-hours of the 60-run κ replication.
- It would give a position-balanced establishment time.

The CPU results above make Stage 2 unlikely to be needed.

## 8. Assessment: does answer-position bias threaten the central contribution?

**It mainly limits scope.** As stated in `manuscript/CLAIMS.md`, the central claim is that keeping reference mass on the penalized competitor preserved the rare rewarded error early in two tasks, and accelerated establishment on number. On the archived data that claim is position-general:
- the effect is positive on every held-out prompt and in every letter and order stratum;
- it is carried by the role component;
- the timing contrast is unchanged under every stratification;
- establishment is simultaneous across letters;
- the stricter all-letter event rules out a pure letter preference;
- fresh seeds replicate the per-letter preservation.

**What position bias does limit:**
1. **Rarity is partly made by arrangement.** The panels' "rare" errors were selected to be rare given letter bias; in the pool, letter order alone moves log odds by 11–14 log units. Results concern errors made rare this way, not errors that are rare for every presentation. This matters most for sorting (see the sort1 review) and is a fair reviewer point for number and copy.
2. **Arrangement shapes learning in both arms.** Order explains about 50–70% of the per-prompt variance of the learned change within each arm. The theory's three independent logits have no letter coupling. The balanced design neutralises it for the A−B contrast, but it is unmodelled.
3. **Copy is position-led.** Its few establishment events started with the miss at A and took up to 741 updates to spread, and its intervention carries about 28% net letter flow. Interpretations of copy events should not be given as position-general.
4. **Constrained readout.** All evidence comes from a three-letter constrained readout. Transfer to free-form generation, where letters do not exist, is untested. This is the largest remaining scope limit, and it is unrelated to the reference-mass mechanism.

**Suggested manuscript additions** (for the authors; not made here):
- One sentence in the experiments section, labelled retrospective: "The A−B effect was positive on all 128 held-out prompts and in each answer-order stratum. Miss-letter strata established within a median of 6.5 updates of each other. The timing contrast was unchanged under position-stratified analysis."
- A limitation noting that screening confounds item and letter order, and that no six-order readout of trained states was made.

## Files

- code/position.py (external record): per-run strata, timing, decomposition and counterfactuals → results/runs.csv (external record), results/marks.csv (external record), results/contrasts.json (external record), results/prompt_differences.csv (external record), results/curves.npz (external record)
- code/position_extra.py (external record): synchrony, fresh-seed check, reference footprint and item features → results/extra.json (external record)
- reproduce.sh (external record)
