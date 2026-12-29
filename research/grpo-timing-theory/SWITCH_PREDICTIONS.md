# Reference-switch forecasts · 2026-12-22 14:23:45 UTC

**Information set at recording.** Locally timestamped conjectures, conditional on the observed prefixes, without independent registration. I know the prior replication, omission, both 2,400-update constant-reference anchor studies and previous forecast failures, the completed [600-update study](../../audit/narval-measurement.md) and its summaries, the user-supplied four-arm design and the existing timing and conversion theory. I have derived the basic switched-clock comparison on paper. I have not inspected any scored continuation outcomes, switch logs or subsequent precision study, or run the new switch simulations. This file adds two tests and changes no previous score.

**Sample and estimands.** Score on maximum number, all 20 matched measurement blocks, the original 128-prompt screen and production readout. A has the original reference. B moves .9 of initial F mass to H with M fixed. Keep κ=.1. Continue each prefix with its actual policy, moments, clock and state through 600, branching at 601, with common scheduled indices and draw uniforms across the four schedules. Retain all parents through 2,400, including successes. Use post-update means of adjusted log ratios x=log(f/h), y=log(m/h) in role order. Please log **both x and y** through 1,200. Use arithmetic mean miss probability for the streak. No precision substitution or selection of successful runs.

### 1. Does a miss advantage outlast part of the competitor gap?

For each log ratio g let E_g be the block mean of [(AA−BA)+(AB−BB)]/2, using within-arm means over updates 1001–1200. Let D_g be the corresponding A−B difference at update 600 from the original prefixes (about 1.196 for x, .983 for y, use unrounded block means). Predict jointly

    |E_x| < D_x    and    E_y D_x > |E_x| D_y .

This predicts contraction of the early competitor contrast and a positive early miss advantage retaining a larger fraction of its starting gap. Equal weights on the two common late references. The last third of a second 600-update window allows relaxation and reduces single-forward noise. The zero and equal-retention boundaries test persistence beyond proportional tracking. Also display each late-reference contrast, raw panel f and m, and the paths over successive 200-update windows. These are diagnostics. This test does not require full convergence of f or identify stored reward.

### 2. Which switch better preserves finite-budget performance?

Let C be the block mean of confirmation update capped at 2,400, with 2,400 for no confirmation. Confirmation is the twentieth consecutive post-update mean m ≥ .10. Predict the **strict order**

    C_AA < C_BA < C_AB < C_BB .

Score as one conjunction. The outer comparisons predict a residual benefit of the early reference at either common late treatment. The middle comparison predicts a larger benefit of the 1,800-update late intervention than of the 600-update early one. It is the most uncertain part. BA and AB receive unequal total reference allocation. This is a forecast about the proposed design, not an equal-dose preference. Historical number incidence (17 vs 3) and little confirmation by 1,200 leave room for rescue. The observed early log-odds gap and substantial remaining movement motivate persistence, but rapid erasure or censoring could defeat it.

**Scoring and limits.** For each test use the pooled matched point estimates, strict inequalities, ties fail. A missing required trajectory or readout makes the corresponding test incomplete. Report each signed margin, paired whole-block uncertainty, leave-one-block-out sensitivity, arm counts and joint censoring. No interval gate. Report incidence by 2,400 separately, including events exactly at the cap. No strict incidence forecast, numerical event rate, copy ordering, interaction sign or precision-corrected score. Sparse historical copy confirmations and uncalibrated transition widths make those comparisons particularly uncertain. Show copy contrasts separately if run.

**What is being extrapolated.** In the cooperative joint-rarity limit the pointwise stronger schedules lead, and a common continuation preserves an early state advantage. In the fixed-prevalence fast-relaxation limit the competitor can equilibrate while accumulated miss input persists. Neither limit forces this fractional relaxation test or the middle timing order for neural training. These two scored predictions are speculative AdamW transfers. Deterministic examples will be reported separately in SWITCH.md in flow units, without mapping them to GPU updates.
