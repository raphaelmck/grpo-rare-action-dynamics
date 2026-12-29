# Stage 1 — Recovered research state

## Inventory

| path | content |
|---|---|
| `research/feasibility.tex` (380 lines) | the feasibility report: definitions (§1), literature reconstructions (§§2–3), failed conjectures (§4), training-dynamics results (§5: Thm A, Thm B, Corollary, Prop C), finite-checkpoint decision (§§6–8: Thm 1, example, finite-sample gates), measurement design (§9: Thm 2), neural pilot and decision (§10) |
| `research/feature_flow.py` | ODE integration and quadrature for §5 |
| `research/checkpoints.py` | four-outcome example and learned-bandit pilot for §§6–10 |
| `output/pdf/safety-signal-feasibility.pdf` | compiled report |

Not present: repository instructions (no README/CLAUDE.md), local copies of
the source literature, and the "separately described literature report"
(the report itself notes this). Mathematical definitions exist only inside
the `.tex`. The directory was not a git repository; I initialized one,
committed the received files unchanged on `main`, and work on the
`audit/independent-verification` branch. Nothing under `research/` or
`output/` has been modified.

## Reconstructed objective

When a policy is trained against an imperfect safety monitor, the measured
flag rate can fall because genuine harm falls (behavioural correction) or
because the monitor loses the ability to see harm (representation change,
"obfuscation"). The project asks (a) which training dynamics separate the
two, and could predict which occurs; and (b) which updates can be justified
with a limited supply of independent labels, and at what review cost. Strand
(a) is §5; strand (b) is §§6–9. The report's own verdict is "reformulate":
pursue §5 as a bounded mechanistic project, and reframe (b) around the cost
of preserving independent oversight.

## Claim ledger

Status codes: **P** = proved in the report; **N** = numerical only;
**L** = reconstruction of a cited paper; **C** = conjecture or proposal;
**D** = definition or identity. "Audit" = my status after this audit.

| claim (report §) | type | audit status |
|---|---|---|
| Replay decomposition $F_q-F_p=\sum(q-p)d+\sum q(d'-d)$ (§1) | D | correct (checked) |
| Literature reconstructions (§§2–3; seven papers, several 2026 arXiv IDs) | L | **not verified** (out of scope; sources not in the repo) |
| Failed conjectures: three-outcome counterexamples, rotation example, curvature example (§4) | P (by example) | arithmetic re-checked; correct |
| Theorem A (§5) | P | **correct**; redundant hypothesis (`02` §2) |
| Theorem B (§5) | P | **correct as stated**; not sharp; interpretation misleading (`02` §3) |
| Finite-time numbers for §5 | N | reproduced exactly |
| Corollary (A3) (§5) | P | **correct with assumptions**; vacuous for bounded features (`02` §4) |
| Proposition C (§5) | P | **correct as stated**; summary-level claim without the coupling restriction is **incorrect** (`02` §5, CE6) |
| "Weight decay, a normalized representation or a KL constraint can change the endpoint" (§5) | C | **confirmed and strengthened**: each removes the residual/sign effect (CE12–14); KL makes the endpoint memoryless (`04` Thm G) |
| Originality of §5 results | C | not established; I found no matching theorem but did no systematic search; the ingredients are classical |
| Theorem 1 and LP formulas (1)–(2) (§6) | P | out of scope; code reproduces the example |
| Four-outcome example, cost 0.54 (§7) | P+N | reproduced numerically |
| Finite-sample gates (§8) | P (sketch) | out of scope |
| Theorem 2, $A_k/8\le E_k\le A_k/4$ (§9) | P | out of scope |
| Pilot table (§10) | N | reproduced exactly |
| Proposed tests of the "practical premise" (§10) | C | partly executed here (`05`); the central sign prediction was not observed |

## What was established versus conjectured before this audit

- *Established (as mathematics):* the §5 statements within their model,
  the §1 identities, the §4 counterexamples, and the reproducibility of all
  reported numbers.
- *Conjectured or unexamined:* that the §5 mechanism describes anything
  beyond unbounded scalar features with a disjoint head and a pure penalty;
  that depth is the relevant variable; that the signed-sharing effect occurs
  in learned networks; that the audit-schedule distinction matters for
  design; and every priority claim.
- *Unverified:* the literature summaries in §§2–3.
