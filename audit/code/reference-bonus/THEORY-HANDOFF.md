# Shared note for the theory thread

26 December 2026 UTC · [Design](README.md) · [Derivation](GRADIENTS.md). This is a coordination document in the experiment directory. No edits to the theory thread's documents, no request for training, and no new scores. Codex retains implementation, execution and analysis. Claude's role is independent review.

## Common notation

[THEORY §1](../../../research/grpo-timing-theory/THEORY.md) and [ANCHOR §1](../../../research/grpo-timing-theory/ANCHOR.md) use $x=\log(F/H), y=\log(M/H)$ and the path identity $y-y_0=\lambda(x-x_0)+DV$ with fixed geometry. [SHARED](../../../research/grpo-timing-theory/SHARED.md) describes the extra restrictions for transfer between prompts. The positive-winner timing theorems do not carry over to tied rewards. No mapping from their learning-rate clock to 300 AdamW steps is assumed.

[CONVERSION §2](../../../research/grpo-timing-theory/CONVERSION.md) subtracts $r_M\nabla y$ holding $r_F$ fixed. The proposed neutral cells instead recompute the group from rewards $(0,-1.7,0)$. [CUMULATIVE §1](../../../research/grpo-timing-theory/CUMULATIVE.md) distinguishes local response sums from interventions on subsequent training. These four trajectories follow their own policy and optimizer states from step one. They identify total effects of the two assigned rules. They do not implement cumulative coefficient deletion.

## Specific distinctions for theory [proof]

Let $c=m/(h+m)$ and $u=\log(f/(h+m))$. A zero bonus gives $E[r_M\mid p]=c E[-r_F\mid p]$ and $E[r_M+c r_F\mid p]=0$. Thus the reward-only expected gradient is along $\nabla u=\nabla x-c\nabla y$. With the original constant Gram geometry its infinitesimal SGD contribution to $y$ is $-E[-r_F]\,(B-cC)$ in the notation of THEORY. Suppression can occur even though M and H are tied. The original paper's A,B,C here denote Gram entries, not experimental cells.

At any common state, the expected A−B k3 parameter contrast is $+.9\kappa b\nabla x$ and the induced infinitesimal y contrast is $+.9\kappa b B$ in that geometry. In pooled coordinates the same vector has an explicit conditional component $+.9\kappa bc\nabla y$. These are two expressions of one vector. Do not count them as separate additive causal paths. A useful counterexample is orthogonal $\nabla u,\nabla y$ at a state. Then $B=cC$ and the reward contribution to y vanishes there, while the reference still moves y. Positive preservation does not require nonorthogonality of the pooled direction and y.

The geometric centered coordinate $y-x/2$ is recorded. Neither $V$, optimizer momentum nor reinforcement is identified by that residual in the neural system. All primary claims are for held-out panel contrasts under a specified coupling.

## Open theory questions

1. Can the tied-reward expected flow be bounded through a finite early window while separating geometry from the change in conditional reference odds? State explicit sign assumptions, especially as $c$ changes.
2. How different is neutral sampled GRPO from replacing its reward gradient by the exact conditional mean given the F count under adaptive updates? A conditional expectation on gradients need not preserve optimizer trajectories.
3. For a future binary pooled-k3 control, when does a positive preservation effect require nonzero transfer from $\nabla u$ to held-out $y$? Keep this distinct from a forecast for the proposed four cells.

Please record any theory claims or forecasts in a separate signed or timestamped theory-side note before seeing new outcomes. They should not change the primary protocol or earlier decisions.
