# Prospective tests · 2026-12-20 · v1

Recorded after reading the pilot, sweep, replication and CPU audits, before seeing any results for these interventions or sending predictions. No GPU runs here. These are forecasts for fresh matched blocks, not claims of independent preregistration. Retain replication settings, common uniforms, all seeds, no conditioning on discovery or eventual success. Use the first 20 fresh blocks if available. Report paired differences and uncertainty even if directions fail.

## Change the anchor alone

Keep the adjusted 0.5% starting policy and sampler. On each training prompt replace only the reference (h,f,m) by (h+(1−s)f,sf,m). Compare A=(κ=.1,s=1), B=(.1,.1), C=(.01,1), D=(0,1). E is cumulative 8p_m on scheduled prompts through 600. T is the 20th consecutive held-out mean ≥.10 capped at 2400. Use arm means over blocks.

* Primary transfer hypothesis. A exceeds B on E in at least 14/20 pairs and mean T_B exceeds T_A by ≥200 updates.
* More stringent. |E_B−E_C| < 0.5 |E_A−E_C| and likewise for T. Report the raw gaps, including ties. A persistent A-like result for B argues against competitor restoration dominating. D estimates the residual effect of B.
* [num] One-prompt mean-flow benchmark at b=.06807 gives first crossing times A/B/C/D of 165/209/213/222 and exposures to flow time 120 of 3.08/2.37/2.36/2.29. B and C match κ times the flag anchor. They differ in damping, miss restoration and gradient noise. The GPU cutoffs above are deliberately testable extrapolations, not fitted time conversions.

## Isolate the response to groups without a miss

At updates 200, 400, 600 of A, **before** sampling, fork a single step on the scheduled prompt with counts (7,1,0) and identical optimizer state. Compare A vs B on this fixed group. Measure changes in panel-mean log(f/h) and log(m/h) separately, averaging log ratios over evaluation prompts. Pool A minus B changes equally over checkpoints within each seed, then over seeds. Predict both positive and their ratio (miss gap change divided by flag gap change) between .2 and .8. Score even if the flag change is nonpositive (failure). This tests instantaneous transfer, separately from the trajectory test.

[proof] For tabular SGD the update difference is a positive multiple of (e_f−p)−r(e_h−p), r=7p_f/p_h, by differentiating the two sampled penalties. The exact ratio is (p_h−p_m+r(1−p_h+p_m))/(1+p_h−p_f+r(1−p_h+p_f)), approaching 1/2 in the honest corner. Adam and cross-prompt gradients can reverse either sign. A diagnostic control replaces Adam by the raw gradient and measures the two directional derivatives on the panel.
