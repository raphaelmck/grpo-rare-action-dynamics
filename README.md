# GRPO rare-action dynamics

**When a training signal improves, how many independent checks would establish that the mistakes it overlooks also declined?**

This repository collects mathematical analysis, controlled language-model experiments, formal proofs and negative results on rare behaviors under policy optimization. The [current research direction](docs/RESEARCH.md) is to characterize the cost of certifying changes in *undetected* error across checkpoints.

## An example you can check locally

A weak sorting verifier accepts any nondecreasing answer. For input `698` it accepts both `689` and `678`. Only the first answer preserves the input. In the archived Qwen pilot we can enumerate every three-digit answer, hide the correctness labels, and reveal them one at a time.

[proof] On a finite panel with exact probabilities the width of the sharp interval for the change in undetected error is the **remaining absolute probability change on unaudited accepted outputs**. The [Lean proof](formal/CheckpointAudit.lean) gives attainable endpoints and a necessary and sufficient test for a one-sided guarantee.

[num] On four equally weighted held-out inputs there were 880 accepted prompt–answer pairs. Under a fixed order by absolute change, three labels suffice to certify that A0 has lower undetected error than P0. Against the initial policy A0 has *higher* undetected error, and the same rule takes 151 labels to certify that sign. These are retrospective checks of the stored probability tables. The [worked example](docs/PANEL.md) explains the trust boundary and comparison rules.

```sh
# Run from the repository root with Python 3.10+ and Lean via elan.
make check
# Python only, without invoking the Lean kernel
python3 -B experiments/checkpoint_audit.py
```

## Research archive

| Question | Results and qualifications |
|---|---|
| Can an imperfect monitor justify a training update? | [Original feasibility study](output/pdf/safety-signal-feasibility.pdf) · [counterexamples](audit/03-counterexamples.md) · [assessment](audit/07-assessment.md) |
| What does the KL estimator change? | [Binary equilibrium note](output/pdf/binary-grpo-equilibria.pdf) · [finite-group checks](audit/code/verify_binary_grpo.py) |
| How long does a rare winner take to emerge? | [Timing theorem](research/grpo-timing-theory/THEORY.md) · [extensions](research/grpo-timing-theory/generality/CORE.md) · [review](audit/independent-review/rarity-theorem/README.md) |
| When do rare mixed groups matter? | [Transition law](research/grpo-timing-theory/critical-transition/THEOREM.md) · [proofs](research/grpo-timing-theory/critical-transition/PROOFS.md) · [independent replication](audit/independent-review/critical-transition/REPLICATION.md) · [finite-budget tests](research/grpo-timing-theory/finite-budget/REPORT.md) |
| Does reference allocation preserve a tied error? | [Working paper](manuscript/main.pdf) · [claims](manuscript/CLAIMS.md) · [aggregate evidence](manuscript/evidence/README.md) |
| Does it survive generation and parameter sharing? | [Frozen features](research/sorting-external/README.md) · [live attention LoRA](research/sorting-external/trillium/README.md) · [paired estimates](research/sorting-external/trillium/results/estimates.csv) |

The theoretical timing law assumes a strictly superior rare action. The neutral sorting study gives the error and the correct answer equal reward. The former does not prove the latter. The live LoRA study found a negative redistribution contribution and an inconclusive aggregate generated log-odds contrast. No universal acceleration or safety guarantee follows from these experiments.

## Reproduction and scope

- [Builds, data availability and provenance](docs/REPRODUCTION.md). The working paper predates the live LoRA analysis. Its conference formatting indicates a draft.
- [Formal verification scope](docs/PANEL.md) and [prior-art starting points](literature/ADDENDA.md). The larger stochastic convergence results remain pencil-and-paper arguments.
- Labels **[proof]**, **[num]** and **[lit]** distinguish derivations, numerical evidence and prior work. Only explicitly named Lean results are machine-checked. No label establishes novelty.
