# Assessment · what remains after comparison with prior work?

28 December 2026 · [Theorem](THEOREM.md) · [Proofs](PROOFS.md) · [Primary-source comparison](PRIOR_ART.md) · [CPU study](VALIDATION.md)

**Verdict.** The outer success formula alone is too elementary to carry the paper. The strongest candidate is the *nonuniformity of the exponential-race approximation*: groups that vanish from the fixed-step limit move the small-step transition by an entire fluctuation width. One can tune the ideal race to balance and still obtain two different limiting hit probabilities in the original algorithm and the reduction. I would seek a focused probability/learning-dynamics paper if independent checking sustains this result. I would not lead a broad ML submission with the original exponent or the random series.

## Claim ledger

| Result | Assessment |
|---|---|
| Suppression exponent, sign threshold, permanent omission and infinite moments in related models | [lit] Substantial overlap with Lin et al., Solovev, Sun and others in the review. Retire as originality claims. |
| Geometric exponential sum, Laplace transform, urn monopoly and asymmetric Gaussian selection | [lit] Existing probability theory and Abraham's policy-gradient results. |
| Width $\delta\asymp\rho$ and outer success CDF in the ideal chain | [proof] Elementary scaling of Abraham's asymmetric race. The competing birth time concentrates. Equivalently integrate the omitted-winner odds. |
| Full fixed-group outer law in elapsed update time | [proof] Additional stochastic argument. Couple rare groups through fixed reinforcement levels and bound the whole remaining trajectory. This identifies the actual failure probability and distinguishes crossing from discovery and color monopoly. A short extension of the earlier equality proof. |
| Finite-rarity separating curve, normal displacement about it and concurrent hitting-time law | [proof] Strongest candidate for a distinct mathematical contribution. Uses actual conditional rates, a uniform drift comparison through arbitrarily long trajectories, and time conversion on the much smaller probability scale. No novelty clearance claimed. |
| Logarithmic perturbation | [proof] Useful check of scope. Sun already exhibits critical log corrections. Appendix only. |

## Why the full field matters

[proof] In the fixed-step limit early winner–competitor pairs are vanishingly unlikely before a fixed number of winner updates. The rare part then resembles the two-color urn. At vanishing step the relevant number of effective winner updates instead diverges. The early incumbent/competitor mixture perturbs the rate ratio in the separating curve by an integrated amount of order ρ. Its transverse noise is order $\sqrt\eta$. The ideal reduction can therefore miss an order-one probability gap at $\eta\asymp\rho^2$. The coefficient of the correction, not the existence of a generic noisy threshold, is the useful prediction. If the coefficient vanishes, a different comparison of scales may be needed. No universal second exponent should be inferred.

The centered displacement proof needs deterministic strictly ordered rewards, monotone extreme credits, uniform separation $C>A$, one prompt and the stated affine geometry. With random rewards even an extreme action's sampled coefficient can change sign. With prompt interference or adaptive normalization the two coordinates generally no longer encode the state. Our failure event is never reaching a fixed mass, not necessarily never drawing the winner or convergence to a particular other action. The theorem covers fixed-length confirmation but does not estimate a last-exit time.

## Strongest empirical discriminator

[num] In a forward CPU check chosen after reading Abraham, the full versus omitted-FM contrast was .324 at a common budget, against a forecast .327. The same small-step normal approximation without the full-group correction would assign both arms the same leading balance in the idealized race. The finite-clock forecast for the full arm uses the exact deterministic center evaluated numerically. The ρ=.01 replication in [Validation §3](VALIDATION.md) remains unrun here. The other grids include material approximation errors. Geometric skipping renders these astronomical budgets computationally testable because null groups have exactly zero effect. This does not make the deadlines realistic for neural training.

## What to check before publication

1. Recheck the terminal sign criterion, the occupation bound (8) and the uniform time conversion (10), especially when the step is exponentially small. These are the parts that go beyond taking a geometric sum limit.
2. Compare the inner correction to existing small-noise separatrix and competing reinforced-urn results before a priority claim. Check whether a more general theorem already implies the displacement result after verifying its hypotheses on this singular time interval. The present comparison resolves the three previously unread Zenodo sources, not the entire probability literature.
3. Reproduce the balanced comparison with independent code. Keep the .01 holdout and use the exact finite budget. No new neural tasks or expensive training are warranted by this argument alone.

The research files and simulations are isolated here. The only other write was an append-only record of the newly verified sources in the workspace literature addendum as required by the workspace rules. No earlier forecasts, mathematical derivations, experiment protocols, or manuscript files were altered.
