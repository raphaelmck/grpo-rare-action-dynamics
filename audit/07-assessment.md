# Independent assessment

## 1. Is the current mathematical mechanism a substantial contribution?

**Not in its current form.** The Section 5 theorems are correct (Theorem A,
Theorem B and Proposition C as stated; the Corollary under its assumptions).
But their headline content depends on four features that do not survive
contact with ordinary training setups:

- **Unbounded feature growth.** The depth transition is an Osgood blow-up
  criterion for feature ascent. Any bounded representation, weight decay, or
  saturating unit removes it, and with it the residual harm and the
  signed-sharing limit (Theorem F; CE12–13).
- **A pure penalty without an anchor.** With a KL term, standard in RL
  fine-tuning, the endpoint is memoryless and the integral criterion is
  irrelevant (Theorem G; CE14). In networks the Gibbs prediction at the final
  monitor scores was accurate to MAE ≤ 0.07, and exactly after long Adam
  training.
- **A disjoint behaviour head.** In shared networks the encoder is itself a
  fast behavioural route. Raising its learning rate 300× left the
  behavioural/evasive conductance ratio at O(1), and harm was eliminated
  (CE18).
- **Asymptotic time scales.** The weak-coupling effect needs times
  $\sim e^{c/\gamma}$ (BC10). Depth 2 and depth 3 are indistinguishable at any
  feasible horizon. Residual limits are not approached by $t=10^{20}$
  (BC11). The audit-schedule counterexample needs audit amplitudes matched
  to an already-collapsed recall (CE8–9).

The report's sharpest prediction, opposite late harm trends for opposite
signed sharing with equally collapsing recall, was not observed in the
small networks I trained. The summary-level claim that a constant audit
restores safety is false for strong coupling (CE6). As a worked example of
how a monitor can go blind while behaviour stalls, Section 5 is sound and
instructive. As a mechanism for realistic training it is too fragile to
carry a paper.

## 2. Should the project be reformulated?

**Yes.** What survived my attempts to break it, and also generalizes:

1. **Observable-coordinate reduction (Theorem D).** Monitor training is a
   gradient flow of detected harm $T=\sigma(z)\sigma(r)$ under a $2\times2$
   metric. This is elementary, but it gives a common language and a
   measurable object (the logit Gram matrix) for every architecture. It also
   gave a real ex-ante predictive gain over gradient alignment on held-out
   runs (ΔAUC +0.20, CI [0.15, 0.25]). The gain comes specifically from the
   product feedback (the ablation loses it) and is concentrated in
   direct-gradient training.
2. **Anchored equilibrium (Theorem G and its Gibbs form).** With a KL
   anchor, final harm is the KL-optimal policy for the *final* monitor
   scores. Behavioural correction obtained earlier is transient. If evasion
   completes, harm returns to the reference level, or above it when harm is
   rewarded. This is simple, close to classical, strongly confirmed
   empirically, and safety-relevant. It predicts that probe-penalized RL with
   a KL term cannot keep gains that the probe stops seeing. *(December 7: the
   Gibbs form belongs to the exact reverse KL. Under Atlas's loss the stationary
   condition is a different function of the final scores. It has a unique
   solution for the k3 term; with standardized groups, uniqueness is open.
   For small KL and reward gaps above about 3×10⁻⁴, its solution is close to
   the reward argmax. In the testbed, runs at small KL whose probe was evaded
   had not reached it on the tested horizon. See
   `atlas-kl-equilibrium.md`.)*
3. **Recall floor (Theorem F).** Bounded representations turn the problem
   into "how low can detection be pushed", with an explicit finite-time
   bound. Here a floor is equivalent to a constant independent audit.

The reformulated question: **"When training against a monitor with the
usual anchors, what detection floor on harmful outputs can representation
change reach while evasion pressure persists, and what does that floor imply
for equilibrium harm?"** This replaces a transient, history-dependent
quantity (integrated recall) with an equilibrium quantity of representation
geometry. It connects to existing monitorability-geometry work
(visible/invisible subspaces) and to empirical work on obfuscated
activations. It is falsifiable at LLM scale: compare final harm under
probe-penalized RL with KL against the Gibbs prediction from the final probe
scores.

Do **not** reformulate by silently weakening the question. The original
question, predicting which regime occurs from quantities available before or
early in training, remains open. In my testbed, two labelled checkpoints and
naive trend extrapolation beat every mechanistic predictor, including mine.
That is a serious negative result for any "theory as early warning" pitch,
and it should be confronted, not avoided.

## 3. Which results deserve further investigation?

Ranked by expected value:

1. **Anchored-equilibrium prediction at scale** (Theorem G/G2). Cheapest to
   test and highest consequence. Needed: a convergence theorem for softmax
   policy gradient with converging scores (open question 2), and an
   experiment with a real probe-penalized fine-tuning run.
2. **The recall floor**, for normalized multi-task representations and
   frozen linear probes. It is the natural theory target after
   reformulation (open question 1).
3. **The reduced-flow predictor** with better closures (Gibbs relaxation;
   growth of $k_{rr}$), evaluated under SGD noise and false positives, and
   against a learned baseline. Pursue it only if the closure improvement
   reverses the early-window result.
4. Sharpened scalar statements (H1–H6). These are correct or well supported
   and worth recording, but they do not justify further investment on their
   own.
5. **Theorems 1–2 (operational strand).** Not audited here. The report's own
   view that Theorem 1 is close to robust detection and DRO, and that
   Theorem 2 needs a justified measurement constraint, stands unverified.

## 4. Status of my own contributions

Theorems D and F and Corollary D1–D3 are elementary deductions (chain rule,
comparison arguments). Theorem G is a short argument on top of the classical
Gibbs form of KL-regularized optimization. Proposition S applies Tikhonov's
theorem under hypotheses (isolated minimizers) that overparameterized
networks usually violate. I did no systematic priority search (open
question 10). My judgment: their value lies in the reframing and in the
empirical evidence, not in mathematical novelty. The empirical evidence
comes from one small synthetic testbed of my own design, with exact
expectations and a precision-one monitor.
