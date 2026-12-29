# An exact audit of a finite panel

For input–answer pairs indexed by i, let p and q be baseline and proposed joint masses, a be the fixed evaluator's acceptance bit, and y be the independent error bit. A label is shared across policies only for the same input and answer under the same correctness rule. The quantity of interest is the **change in undetected errors per attempt**, rather than error conditional on acceptance.

$$
w_i=a_i(q_i-p_i),\qquad \Delta=\sum_i w_i y_i.
$$

[proof] For reviewed set S let D be the sum of the known contributions. If any completion of missing binary labels is allowed, then

$$
L=D+\sum_{i\notin S}\min(0,w_i),\qquad
U=D+\sum_{i\notin S}\max(0,w_i).
$$

Setting each missing label to one only on positive weights realizes U. Reversing this choice realizes L. The attainable values can have gaps. Every valid enclosing interval has width at least $U-L=\sum_{i\notin S}|w_i|$. Each audit removes exactly its absolute weight from the width. Sorting by this weight minimizes width for a fixed number of equally priced reviews by an exchange argument. The number needed to determine a **sign** also depends on the labels revealed.

## A four-input replay [num]

The [data](../research/generative-grpo/results/sorting-strings.csv) come from the [Qwen3-1.7B frozen-feature pilot](../research/generative-grpo/README.md). Each fold averages four streams, and each of the four held-out inputs receives mass 1/4. The table contains 1,000 strings per input, 220 of which pass the nondecreasing test. A0 and P0 differ in their training references. Both rewarded the correctly sorted output and accepted incorrect outputs equally. These are comparisons of mixtures over streams.

[Replay code](../experiments/checkpoint_audit.py) orders the accepted rows without reading their correctness labels. It reveals exact multiset correctness until zero is excluded. It then uses all labels to check the result. The choices and dataset were already known during development. Each comparison starts with no labels.

| Proposed minus baseline | Reviews by absolute change | Reviews by proposed mass | Reviews by pooled mass | Interval at first stop by change (pp) | All-label change (pp) |
|---|---:|---:|---:|---:|---:|
| A0 − P0 | 3 | 6 | 5 | [−0.772639, −0.063232] | −0.610716 |
| A0 − initial | 151 | 144 | 169 | [+0.000354, +0.049006] | +0.030888 |
| P0 − initial | 4 | 5 | 5 | [+0.057739, +0.745451] | +0.641605 |

For the first line the three decisions are `698 → 689` correct, `698 → 678` wrong and `370 → 037` correct. The margin is already strictly negative even if all other labels are assigned adversarially. One prompt strongly influences the result. There is no claim of generalization or of an optimal sign-testing strategy.

## What Lean checks

[CheckpointAudit.lean](../formal/CheckpointAudit.lean) uses signed integers in a common unit. It proves enclosure (`bounds`), endpoint witnesses (`attained`), a necessary and sufficient one-sided certificate (`certify_iff`), width (`width`), and the lower bound for any covering interval (`unavoidable`). The Python driver converts each printed decimal to an exact rational, uses a common denominator and emits a concrete Lean proof for each row of the table under the absolute-change rule. For increases, it negates the contrast. The kernel checks the upper bound via `decide +kernel`. Run `make check` to see the axiom dependencies.

The trust boundary includes CSV decoding, the selected weights, label oracle, row uniqueness, aggregation and the generation of Lean input. The guarantee is for the exported numbers. The original model's floating-point computations, the search for an audit order, label quality and a sampled population guarantee are outside the formal proof. The data are a diagnostic with a known oracle. A model that can generate unseen strings requires a separate sampling argument.

Three earlier Lean files cover [paired monitor bounds](../audit/lean/PairedBounds.lean), [rank-one adapter drift](../audit/lean/LoRADrift.lean) and [an AdamW witness](../audit/lean/AdamWMonitor.lean). These results have their own hypotheses.
