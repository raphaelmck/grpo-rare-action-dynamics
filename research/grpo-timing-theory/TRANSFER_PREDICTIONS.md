# Head scaling check · prospective CPU predictions
2026-12-27 21:22:40 UTC

Information set before running fresh streams. Historical letter A0/P0, pilot, transfer-check summaries and retrospective decomposition of the 30 original projected heads are known. No continuation outcomes used. This is an internal timestamp, with no external registration. All older forecasts stand.

Use exactly the transfer-check 64/52 training/test split, projection, 100 updates, neutral rewards, sampled k3 and Adam. Use **384 new paired streams** with seeds 8371001 + 10j, j=0,…,383, same +1/+2 conventions. At evaluation only, multiply both trained residual heads by c. Score A0 minus P0 in **mean per-input log(M/H)** over the 52 then over streams. No resampling of targets.

* Primary [num, forecast]. Positive at c=.075 and negative at c=.45. Require both strict signs of the means. This predicts a reversal on the same weights. The archived tangent and second-order term give .03588 c − .17932 c², hence about +.00168 and −.0202. Numerical magnitudes are calibration aids. Report uncertainty separately, including if either sign is unresolved.
* Secondary [num, forecast]. At c=1, the contrast is negative and becomes positive after subtracting the first-digit component of the conditional M KL contrast (baseline conditional weights, arithmetic mean of within-bucket log odds). Require both strict signs. This tests where pooling matters. It changes the diagnostic, not model probabilities.

No sign prediction about the mean probability M, an individual seed, another feature panel, a smaller training step, or a LoRA continuation. Do not select a different scale or bucket after seeing the results.
