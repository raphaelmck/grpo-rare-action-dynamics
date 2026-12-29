# Counterexamples to overly broad readings

Unless noted: b=.06807, rewards (0,−1.7,.3), G=8, κ=0, hit at m=.10, time in learning-rate units. "Flow" is the exact mean gradient, "sampled" is 400 runs per level. All numbers [num] are from [results/](results/). Derivations are [proof].

## 1. "Independent logits give an inverse square"

False beyond one competitor. For n competitors whose advantages are negative at the corner, let G_F be the Gram matrix of their contrasts and c the cross terms with M. All competitor odds decay like 1/t, so G_F w=1 fixes the mix of updates and M is suppressed with λ_eff=cᵀG_F⁻¹1 (all weights positive). For independent logits λ_eff=n/(n+1) and the exponent is **n+1**.

| n | Rewards of competitors | Predicted | Flow slope | Sampled slope |
|---:|---|---:|---:|---:|
| 1 | −1.7 | 2 | 1.998 | 1.984 |
| 2 | −1.7, −.6 | 3 | 2.995 | 2.987 |
| 3 | −1.7, −.6, −1.1 | 4 | 3.991 | 3.865 (stops at ρ=3·10⁻⁴) |

A language model has many losing responses, so "two" has no special status there. Relabeling also matters: splitting F into two independently parameterized copies changes the exponent without changing the task.

## 2. "The rare winner always emerges"

False for λ≥1. At λ=1 the flow time is exponential in 1/ρ: 1.0·10²¹ at ρ=.0025. At λ=1.2 the flow does not reach the threshold by 10⁴⁰ for ρ≤.01. In sampled runs M may never be drawn again (step .05, 10¹⁴ updates):

| λ | ρ=10⁻³ | ρ=10⁻⁴ |
|---:|---:|---:|
| .5, .8 | .000 | .000 |
| 1.2 | .090 | .785 |
| 1.5 | .368 | .905 |

## 3. "The exponent does not depend on group size"

True only for fixed G and ρ→0. With reward-SD normalization and Gf≫1, the advantage of F scales like √f, so f falls like t⁻² and the exponent is 1/(2(1−λ)), half as large. The infinite-group flow gives 1.000 at λ=1/2. Sampled local slopes at λ=1/2, from ρ=.01 down to 3·10⁻⁴:

| G | Local slopes |
|---:|---|
| 8 | 1.75, 1.90, 1.98 |
| 64 | 1.34, 1.75, 1.92 |
| 512 | .82, 1.33, 1.76 |

Raw (unnormalized) advantages keep the exponent at 2.

## 4. "The law is a property of policy gradient"

False. Natural gradient on the same problem takes 2.09, 3.03, 3.96, 4.89 at ρ=10⁻³ to 10⁻⁶: logarithmic, with no λ. The project's Adam controls show no stable exponent either.

## 5. "A small KL penalty speeds up the rare winner"

Depends on the sign of λ. If suppressing F *helps* M (λ<0), the penalty stops that help. At λ=−.5, κ=.1 multiplies the time by 1.13 at ρ=10⁻³ and by 3.66 at 10⁻⁵. The scale is then the slower of the two regimes, not the faster.

## 6. "The asymptotic law ranks the arms at accessible rarity"

False. At ρ=.005 the asymptotic constants predict that κ=0 is faster (ratio .68). My sampled medians are 230.8 and 169.2, so κ=0 is slower (ratio 1.36).

## 7. "Competitors must be worse than the incumbent"

False. With r_F=.15, between H and M, F first takes over and then H acts as the losing competitor. The flow exponent is again 2. With r_F=0 there is no suppression and the exponent is 1.

## 8. "Initial probability plus a time rescaling is enough"

False within the model. Multiplying the Gram matrix by c divides time by c and leaves λ unchanged. At fixed probabilities and self-gains, λ=.4 and .6 give .78 and 1.39 times the λ=.5 time at ρ=.02, but .59 and 2.18 at ρ=.005. The gap widens with rarity, so no single rescaling absorbs it. This is the theorem's real content.

## 9. "It applies to errors that earn full reward"

False. With r_M=r_H the reinforcement term β₀ vanishes and there is no such clock. The manuscript's sorting task is exactly this tied case.
