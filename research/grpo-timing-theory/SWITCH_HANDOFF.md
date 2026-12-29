# Manuscript handoff after the 600-update study

22 December 2026 · Supersedes the placement advice in [HANDOFF](HANDOFF.md). Historical forecasts and protocols remain unchanged. [Study](../../audit/narval-measurement.md) · [Switch results in the mathematical models](SWITCH.md) · [Prospective neural tests](SWITCH_PREDICTIONS.md)

## Lead with preservation, then test persistence

**[num]** More competitor reference mass preserved more opportunities for the rewarded error on both tasks. Mean held-out miss probability **fell in every arm**. A lost less than B. At update 600 the A−B probability gaps were .0749 and .0722 percentage points on number and copy. No trajectory established in 80 runs. The earlier independent 2,400-update studies found 17 versus 3 confirmations on number and 2 versus 0 on copy. The latter had 18 jointly censored pairs. These are different cohorts. Do not splice their paths.

| Paired A−B through 600 | Number | Copy |
|---|---:|---:|
| Expected misses | +1.946 | +1.567 |
| Standardized miss input | +.542 | +.443 |
| Realized immediate miss contribution to mean y | −.020 [−.102, .054] | −.007 [−.061, .050] |
| Remaining movement | +1.003 [.787, 1.220] | +.545 [.326, .821] |
| Total mean y movement | +.983 | +.538 |

All 693 natural mixed groups in 48,000 updates were forked. [CPU reconstruction](switch_check.txt) reproduces these paired means from the [parent summaries](../../audit/results/narval-measure1/parents.csv) and [deletion rows](../../audit/results/narval-measure1/realized_mixed.csv). Intervals above are the study's descriptive paired 95% intervals. The isolated miss effect was positive on average within each cell. Its **difference** is unresolved. Random-time conditional estimates of the held-out contrast were +.042 [−.036, .113] and −.001 [−.063, .056]. These distinct estimates are consistent with substantial uncertainty. Earlier miss rewards can reappear via later states and moments in remaining movement. Six sampled times did not separate that remainder reliably. Avoid attributing it exclusively to KL, competitor suppression or momentum.

## What the gradient evidence changes

**[proof]** For source gradients a,b of competitor and miss log odds and held-out mean y gradient l, the zero-current-input Adam metric P gives $b=e+\lambda a$ and $l^\top Pb=l^\top Pe+\lambda l^\top Pa$. R divides the **residual** term by the local residual norm squared. The optimizer receives the full input. Average products within state before pooling.

**[num]** At A landmarks, R was .694 versus .283. The [residual products](../../audit/results/narval-measure1/geometry_split.csv) were 25,592 versus 10,655. Aligned products were 41,944 versus 53,318. The aligned difference offset about 76% of the residual gap. Full products were 67,536 versus 63,973, difference 3,563 [−3,676, 10,380]. This concerns one metric. Raw full products were 1,116 versus 640. Pure 7H/1M held-out responses were .01779 versus .01352 in y, with the opposite ordering in mean probability. A residual deficit alone cannot explain the timing contrast.

The mean projection slopes were .585 and .784. [Recounting the A landmarks](switch_check.py) gives **32/60 and 53/60 above .5**, violating the two-prompt proof's slope restriction at those states. A local projection does not establish common competitor directions, a nonnegative residual kernel, fixed geometry or identity of training and held-out panels. At 600 the paired mean x gaps were 1.196 and .604. Subtracting the landmark mean slope times this gap from the y gap gives .283 and .064. These descriptive residuals cannot be interpreted as measured stored reinforcement. The projection changes across prompts and time, and the product of means omits covariance.

At the A-state 7H/1F reference fork the mean y changes were .01864 and .00476. F inputs were .21653 and .08187, and raw derivatives per F input 1,232 and 713. Restoration moves mass from H to F and differs from removing an F penalty or deleting miss reward. Both input and geometry matter. BF16 layout reversed the pure response sign at 16/60 and 23/60 landmarks. Keep production scores and report precision sensitivity separately. The forward residual cannot be read as curvature alone.

**Forecast record.** One of five passed. R passed. Q failed with an unstable number denominator. The absolute adaptive-versus-residual test failed. The raw local norm and absolute pure-response tests narrowly failed at .8522 and .7600 of number against .85 and .75. Preserve both older ratio failures and the copy trajectory and matched-product failures in [EVIDENCE](EVIDENCE.md). No retrospective threshold revision.

## Placement and next test

* **Main text.** Keep [SHARED Theorem 1](SHARED.md) as the scalar mechanism under explicit assumptions. Keep the finite-group coefficient, exact controlled one-step identity, [cumulative accounting](CUMULATIVE.md) and the two-term projection identity. Show absolute effects and signed remainders with exposure. If the switch study is included, state the common-continuation ordering and the two cutoffs in [SWITCH §§2,5](SWITCH.md) as model implications.
* **Appendix.** Move SHARED Theorem 2 and its overlap illustration here. Keep the full Adam decomposition, censoring and nonidentification examples, fixed-b relaxation, equal-allocation reversal, weak-alignment exception and numerical checks here. Preserve the original timing proof and weak-penalty qualifications where used.
* **Withdraw as explanations of the observed task difference.** Weak full miss transfer inferred from R alone, increased immediate reinforcement inferred from exposure, a dominant adaptive denominator inferred from the old reference ratio, and a specific long-run mediation share inferred from the remainder. The evidence supports none of these. Keep the historical hypotheses visible as tested hypotheses.

The switch study can distinguish persistence under common late treatment from rescue under common early history. Retain the full optimizer at 600. Log held-out x and y as well as mean m through at least 1,200. Report all four arm means, the four simple effects, paired uncertainty, incidence, capped time and censoring separately. A surviving y gap after x relaxes would show history dependence beyond proportional tracking. It would leave the storage mechanism unresolved. Freeze the theory here.
