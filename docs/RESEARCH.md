# How many independent reviews does a training run need?

**Research objective.** Determine when labels collected for one language model checkpoint can certify a later change in undetected error. The intended contribution is a matching lower bound and an implementable audit rule for a sequence of policies. This is a research proposal. The [finite-panel baseline](PANEL.md) is the established starting point.

## A decision at each checkpoint

Let a row be a prompt and a complete response. Fix a prompt law, a cheap acceptance rule $a$ and an expensive binary error label $y$. Under policy $p_t$, the rate of undetected errors per attempt is $R_t=\sum_i p_t(i)a_i y_i$. For each proposed checkpoint compare $R_t$ with the last approved checkpoint. Require the probability of **any** false certificate of improvement over the run to be at most $\delta$. To rule out an algorithm that always abstains, require a decision when the change exceeds a specified indifference band in either direction, subject to a stated sampling budget.

Track independent labels, model samples and probability evaluations separately. A claim of label efficiency that requires unbounded generation would have limited practical use. Start with fixed ground truth for an identical row. A changing evaluator or noisy human label is a later extension.

## Theorem discovery target

For contrast $w_t=a(p_t-p_{\mathrm{approved}})$, the known part of the change can be reused exactly. An unreviewed row can still move a decision according to its signed weight. For a finite revealed family the smallest shared set that guarantees interval width at most $\epsilon_t$ for every comparison has cost

$$
\min_{S}\ |S|\quad\text{subject to}\quad
\sum_{i\notin S}|w_t(i)|\leq \epsilon_t\quad\text{for each }t.
$$

[proof] This characterization follows row by row from the sharp interval theorem. The same unknown labels may realize different worst cases for different checkpoints. A simultaneous guarantee must cover every such world. For a fixed family the worst-case width is independent of observed label values, so an adaptive procedure cannot beat the optimal set on this width objective. This simple covering problem is a baseline. It leaves out margins, sample access and training feedback.

**Open target.** Characterize the additional independent labels needed when checkpoints arrive sequentially, generation exposes only samples, and the next policy can depend on previous review decisions. Seek a rate in terms of overlap of the *changes*, their unresolved tail mass, the decision margin and the information released to training. Give a matching family of indistinguishable environments and a procedure with simultaneous validity. Distinguish exact reuse of a row's correctness from statistical reuse of an old sample to estimate a changed distribution.

Start with two checkpoints and three test families. Include repeated movement inside an audited set, disjoint new mass each round, and an adaptive update that shifts mass toward unresolved outputs. In the last family, first prove or refute that a useful bound is possible when only the pass/fail bit is returned. If new support can force linear cost, identify a measurable restriction under which reuse helps. Compare with active testing, multiple-policy evaluation, adaptive data analysis, online covering and sequential confidence bounds before claiming a contribution. The [literature record](../literature/ADDENDA.md) is a starting point.

## Proof and experiment gates

1. **Discovery.** Give the estimator's information set, sampling oracle, margin and comparator. Derive a lower bound and a matching constructive upper bound, or a sharp separation between feedback models. Check that the result cannot be obtained by a direct substitution into a known theorem.
2. **Lean.** Formalize the finite adversarial construction, the algorithm's deterministic certificate and the reduction connecting them. Name any remaining probabilistic assumptions explicitly. Check small finite panels by exhaustive enumeration and include negative cases.
3. **Focused validation.** Freeze an audit policy on development tasks. Use held-out code problems with a cheap visible-test verifier and independent hidden tests as the operational label. Fix the test suite, generation budget, checkpoint schedule, error band and confidence budget. Treat hidden tests as an imperfect operational definition of correctness. Separate held-out evaluation from any feedback used to train. Compare uniform fresh review, pooled mass, absolute change, stratified active testing and the proposed rule at equal sampling cost.
4. **Evaluation.** Report run-level false approvals, abstention outside the band, distinct labels, model calls, disagreement with a fully labelled evaluation panel, and sensitivity to unseen-support mass. Use independent training runs as experimental units. A finite fully labelled panel establishes a replay benchmark only. Claims about all generations require a population sampling argument.

Advance to a larger model only if the mathematical result makes a quantitative prediction that separates the methods on untouched data. Stop or narrow the claim if the rate reduces to standard off-policy evaluation or if label savings disappear when unseen outputs are accounted for.

## Why this sequence

Resolution describes a bottom-up connection between [small models and Lean](https://resolution.org/post/learning-theory-agenda) and a two-way relationship between [oversight theory and empirical tests](https://resolution.org/post/scalable-oversight-agenda-1). This project adopts that workflow independently. The older GRPO studies provide controlled stress cases. The proposed certificate should apply regardless of the optimizer or KL estimator.
