# Manuscript handoff · one wrong choice versus many wrong strings

**Main text.** [proof] Proportional reallocation preserves the reference odds of every accepted error against the correct string. With a single correct string H and a set of accepted errors M, the trained contrast satisfies
$$
\Delta\log\frac{p(M)}{p(H)}
=
\sum_{\ell\in M}\mu_0(\ell)\,\Delta\log\frac{p(\ell)}{p(H)}
+\Delta\mathrm{KL}(\mu_0\Vert\mu),
\qquad \mu=p(\cdot\mid M).
$$
Here Δ is original minus proportional, and $\mu_0$ is fixed at initialization. Extra redistribution under the proportional arm reverses a positive fixed-weight comparison exactly when its excess KL exceeds that comparison. For a single displayed omission, the redistribution term is identically zero.

**Evidence to pair with the equation.** [num] In the original generated sorting check, the mean raw response was +.0374 on the source input and +.00267 on unseen inputs. The planned sign test after 100 updates was inconclusive (11/30, p=.20049). In a follow-up with 384 fresh paired streams on the same panel, fixed-weight log odds favored the original reference by .0443, but redistribution contributed −.0846. Pooled log odds favored the proportional reference by .0403 (A−P 95% paired bootstrap interval −.0566 to −.0236). As predicted, fixing only the first-digit bucket weights reversed the comparison to +.0254 [.0165,.0345]. This is a different diagnostic on identical trained policies. Absolute accepted-error probability was .149 percentage points lower under the original reference.

**Most discriminating intervention.** [num] In 192 additional pairs, keeping only the head component along the mean training root feature gave −.0370 [−.0569,−.0164]. Removing that component gave +.0191 [.0117,.0269]. Both directions were predicted before these fits. The same shared feature direction carries most of the positive initial transfer. Its finite effect depends on pooling.

**Appendix and limits.** Include the prefix proof, scale test (.45 sign uncertain), projection dependence, SGD controls and failed rotation threshold (+.02961 versus required >.03). Exact-gradient SGD can reverse. Adam changes the effect even under a kernel-preserving rotation. Neither the decomposition nor these CPU interventions identify the training mechanism in attention LoRA. The historical letter effect (+1.298 at 600) and the proposed bonus interaction are distinct endpoints. Retain all original decisions.

**Next discriminating test.** On identical generated strings and panels, compare a frozen-backbone head with Q/V LoRA. Hold the base probabilities, proportional leaf targets, reward, budget and paired streams fixed. Report achieved update sizes, initial cross-input response, actual logit displacements, fixed-weight odds and conditional KL by depth. A negative fixed-weight contrast would locate failure before pooling. Positive fixed-weight contrasts with a larger excess KL only for the head would support differential pooling. No forecast on continuation outcomes.

[Derivation](TRANSFER.md) · [Evidence, failures and reproduction](TRANSFER_RESULTS.md) · [Scale record](TRANSFER_PREDICTIONS.md) · [Geometry record](TRANSFER_GEOMETRY_PREDICTIONS.md)
