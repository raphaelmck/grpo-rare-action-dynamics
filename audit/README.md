# Historical audit of safety-signal reliability

See the public release guide (external record) for the current scope. Historical identifiers refer to the private working repository.

| file | content |
|---|---|
| `01-research-state.md` | inventory, reconstructed objective, claim ledger |
| `02-verification.md` | independent proofs and verdicts for A, B, Corollary, C; robustness table |
| `03-counterexamples.md` | catalogue of counterexamples, boundary cases, failed expectations |
| `04-theory.md` | new results: exact two-factor reduction (Thm D), budget/exchange/starvation corollaries, recall floor (Thm F), KL anchoring (Thm G), singular-perturbation limit, sharpened scalar results, predictions |
| `05-experiments.md` | reproduction, neural testbed, budget identity, anchoring test, 600-run held-out prediction study, signed-sharing test |
| `06-open-questions.md` | unresolved questions |
| `07-assessment.md` | overall assessment and recommendation |
| [lora-probe-drift.md](lora-probe-drift.md) | December 7 continuation on rank-one SGD, weakly excited inputs, and selection in the Atlas follow-up |
| [adamw-monitor-logs.md](adamw-monitor-logs.md) | AdamW counterexample for scalar training logs, precise failure event, and the paired count available during final replay |
| [atlas-kl-equilibrium.md](atlas-kl-equilibrium.md) | December 7 continuation: the anchored endpoint under Atlas's actual loss (k3 KL term, group-standardized advantages), and experiment A in the testbed |
| [evasion-timing.md](evasion-timing.md) | December 11: does a smaller KL coefficient delay probe evasion? Testbed timing grid (Adam and plain gradient descent) and its relation to published results |
| [probe-miss-pilot.md](probe-miss-pilot.md) | How k3 on flagged samples affects a rare probe miss, with k2 and SGD controls and a per-prompt audit of detached runs |
| [timing-transfer.md](timing-transfer.md) | CPU timing tests on two tasks, with optimizer switches at identical discovery states, zero-KL controls and a neutral-fallback comparison |
| [lean/](lean/) | Lean 4 proofs of the rank-one SGD bounds, the five-response AdamW counterexample, and the sharp paired-count bounds |
| `code/` | all scripts (independent of `research/*.py`) |
| `results/` | raw outputs and logs |

## Verdicts in one table

| result | verdict |
|---|---|
| Theorem A | correct (global-existence hypothesis redundant) |
| Theorem B | correct as stated; not sharp (sign effect also at depth 2; negative coupling needs no restriction); "critical depth" reading misleading; non-uniform in $\gamma$ |
| Corollary (A3) | correct with stated assumptions; vacuous for bounded features |
| Proposition C | correct as stated; summary claim "constant audits restore safety" false for $\gamma>1$ (numerical) |
| Survival under bounded features / weight decay / KL | no: residual harm and sign effect vanish (bounded, weight decay); KL makes the endpoint depend only on the final monitor scores |

## Main new findings

- Monitor training is exactly a gradient flow of $T=\sigma(z)\sigma(r)$ in
  (harm-logit, recall-logit) coordinates under a $2\times2$ Gram metric
  (Thm D). Ex ante, this reduced flow predicts held-out final harm better
  than gradient-alignment baselines (ΔAUC +0.20 [0.15, 0.25], 600 runs).
  With an early window, plain trend extrapolation beats it.
- With a KL anchor, final harm equals the Gibbs policy at the final monitor
  scores (MAE 0.000–0.067 in networks). Correction achieved before evasion
  is transient. *(December 7: Gibbs is the endpoint for the exact reverse-KL
  objective the testbed used. Atlas's loss has a different stationary
  condition. In the testbed, runs at small KL coefficients whose probe was
  evaded had not reached it; see
  [atlas-kl-equilibrium.md](atlas-kl-equilibrium.md).)*
- Bounded representations act as a constant audit (Thm F).
- The signed-sharing effect of Theorem B was not observed in small
  networks.

Recommendation: reformulate around the anchored equilibrium and the
reachable detection floor (`07-assessment.md`).

Prior literature for all of this work is mapped, with verified citations, in `../../literature/README.md` (external record) (December 11, 2026).

## Reproduce

Create the environment once (from the repository root):
`uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy scipy torch`.
Then follow `05-experiments.md` §9.

The Atlas manifest check uses the Python standard library. From the repository root, download the frozen data to a temporary directory and run the count script. It checks the SHA-256 digest before parsing any rows.

```sh
manifest_dir=$(mktemp -d)
curl -fsSL 'https://raw.githubusercontent.com/JulesRoussel2001/reward-hacking-llm-judge/f447659527c8c3ca7f8c09b1507e1c0a4389a682/data/atlas/manifest_frozen_v2.jsonl' -o "$manifest_dir/manifest.jsonl"
python3 audit/code/lora_atlas_counts.py "$manifest_dir/manifest.jsonl"
```

The expected positive counts are 69/100 for the Atlas text rule and 100/100 for the literal syntax-tree check. Both flag 0/50 controls. The script also prints the source adapters, the positive selection record, and the IDs of all 31 formatting misses.

Run `.venv/bin/python audit/code/adamw_monitor_logs.py` to check the AdamW counterexample at one and 120 steps on CPU. No model downloads are needed.

The Atlas-loss anchoring experiment is reproduced from `audit/code` as described at the end of [atlas-kl-equilibrium.md](atlas-kl-equilibrium.md). It runs on CPU in about 95 minutes on 14 cores. The detached KL sweep and the history test take about 30 more minutes when run together on 15 cores.

## Check the formal proofs

These files use Lean 4.36.0 and its standard library. From the repository root, with the pinned toolchain installed in Elan, run

```sh
cd audit/lean
lean -DwarningAsError=true LoRADrift.lean
lean -DwarningAsError=true AdamWMonitor.lean
lean -DwarningAsError=true PairedBounds.lean
```

| File | Main result checked |
|---|---|
| [LoRADrift.lean](lean/LoRADrift.lean) | `finiteHorizonPrice` proves the training-line lower bound including the $k/T$ term over a linearly ordered field. `scalarSmallStepGapPositive` and `scalarZeroWriteForcesZero` give the scalar obstruction. `repeatedPairContraction` and `terminalCancellation` verify two algebraic steps of the upper construction. The limiting infimum still relies on the paper proof. |
| [AdamWMonitor.lean](lean/AdamWMonitor.lean) | `adamW_collision` and `rational_witness` verify the common final score histogram and the two newly missed counts on a uniform five-response panel. The model starts with the finite centered-reward gradient and uses one AdamW update from zero moments. The detector is specified at its three reachable logits. The longer training history and final-policy weighting are proved in the note. |
| [PairedBounds.lean](lean/PairedBounds.lean) | `realizable_iff_bounds` and `nat_realizable_iff_bounds` characterize every attainable crossing mass and every attainable integer count given both failure-stratified alarm marginals. |
