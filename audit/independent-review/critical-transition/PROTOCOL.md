# Replication protocol, recorded before running

Recorded 2026-12-29, before any path at rho=.01 was simulated and before opening the target's `.cpp` or `.py` files.
I had read its THEOREM, PROOFS, VALIDATION and stats files, so the forecasts and the earlier rho=.0125 result
(.7310 / .4072) were known to me. This is a local record, not an external registration.

**Implementation.** `checks/holdout.cpp`, written from the text specification. G=2, rewards 0,-1.7,.3, sample SD with
no offset, A=1, C=2, B=1+delta, b=.25, first post-update winner mass >= .10.
State is the integer count of competitor and winner steps; log odds are recomputed from the counts at each event, so
no rounding drift accumulates. **Null groups**: each event waits a geometric number of groups with the exact total
probability 2(hf+hm+fm) of a non-null pair. **Elapsed time** is eta times all groups, in double precision (the budget
e^140.67 is representable; `long double` is 64-bit on this machine). **Control**: an F,M pair costs one group of time
and changes nothing. No shortcut for eventual failure or success.

**Validation passed before this record.** Event chain against a literal one-group-at-a-time sampler with generic
advantages, 8 cells, 10^6 paths each: largest |z| 1.69 (`results/sim_validation.txt`). A first attempt used cells
starting at the threshold and showed one z=2.7; it is kept in `sim_validation_first_attempt.txt`.

**Holdout.** rho=.01, delta=4rho/(1+4rho)=.0384615385, a eta=4e-4, log(1+t)=140.67068 (recomputed: 140.670683).
4,096 paths per arm. Seeds 20261229 (full) and 20261230 (control); xoshiro256++ streams per path. One run, no reruns.

**Acceptance (the frozen criteria).** |full-.7334|<=.05, |control-.4013|<=.05, difference >.20. All three needed.

**Declared weakness, before the run.** The first-order centre predicts .7558. It lies inside the same +-.05 band, so
passing cannot favour the exact centre over the first-order centre.

**Exploratory (no pass/fail).** Predictions in `results/exploratory_predictions.txt`, commands with seeds in
`results/exploratory_commands.txt`.
- E1: the holdout cell with 262,144 fresh paths per arm (seeds 31337001, 31337002). Compare probit(full)-probit(control)
  with .8731 (exact centre) and .9428 (first order).
- E2: G=8 with unfavourable, zero and favourable mixed-group coefficient. Control: update zeroed on every group with
  two or more non-H draws.
- E3: steps down to .01 rho^2, at a coupling where the first-order centre predicts .4013 throughout.
- E4: fixed-step establishment probability against my own frozen benchmark, not the target's text.
