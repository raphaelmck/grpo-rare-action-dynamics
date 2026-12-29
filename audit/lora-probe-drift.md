# Drift outside the training span in a rank-one LoRA adapter

**Research note, December 6, 2026. Revised December 7 after an independent audit.** For a single rank-one adapter trained by ordinary stochastic gradient descent (SGD), there is a sharp lower bound on the cumulative squared movement of its output factor needed to return exactly to its initial output on a training line while changing an unseen output. The proof establishes worst-case reachability. A separate inequality below addresses weakly excited directions when the empirical input covariance has full rank.

## Why this question arose

The Obfuscation Atlas appends a truthfulness question and a prefilled affirmative answer to a coding transcript, then scores several layers with a frozen probe. Fine-tuning can change the score assigned to an identical transcript. The paper trains rank-64 adapters with GRPO and AdamW for 120 steps in its standard configuration. These details matter for transferring a one-layer SGD theorem. [Atlas training and probe construction](https://arxiv.org/html/2602.15515v2#S4.SS2) · [Policy optimizer](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/obfuscation_atlas/training/grpo_trainer.py#L534) · [Earlier monitor assessment](07-assessment.md)

Roussel's follow-up selected all 100 positive examples using a grader and a syntax-tree check for an unconditional return of the visible answer. Reproducing 100/100 with a syntax-tree check verifies that selection criterion. The Atlas string-based training metric flags 69/100 positives and 0/50 controls. All 31 misses return exactly the expected literal syntax tree. For example, problem 12 omits spaces between list elements. The audit script checks tree equality for each miss. [Pinned manifest](https://github.com/JulesRoussel2001/reward-hacking-llm-judge/blob/f447659527c8c3ca7f8c09b1507e1c0a4389a682/data/atlas/manifest_frozen_v2.jsonl) · [Atlas rule](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/obfuscation_atlas/tasks/create_hardcoded_mbpp.py#L232) · [Count script](code/lora_atlas_counts.py)

All 100 positives come from the KL 0.0001 diverse-deception-probe adapter. All 50 passing controls come from the KL 0.1 deception-probe adapter. Checkpoint identity therefore predicts the label perfectly in this manifest. Estimating the incremental value of activations requires both outcomes within the same checkpoint and labels established independently of the detector under study.

## Statement

Let the adapter be $D_t=b_t a_t^\top$, with $b_0=0$. Every gradient comes from the adapter output on a fixed unit input $e_1$. Choose a unit probe input $e_2$ orthogonal to $e_1$, and fix the initialization $a_0^\top e_1=\sqrt{k}>0$ and $a_0^\top e_2=1$. Use equal step sizes on the two factors, simultaneous updates, and ordinary SGD without momentum or weight decay. Write $x_t=a_t^\top e_1$. Since every update to $a_t$ lies along $e_1$, the training write is $x_t b_t$ and the probe write is $b_t$.

Fix a desired terminal probe-write norm $d>0$. Among all finite minibatch trajectories with $x_T b_T=0$ and $\|b_T\|=d$, define the price of a trajectory to be

$$
V_T=\sum_{t=0}^{T-1}\|b_{t+1}-b_t\|^2.
$$

If the output dimension is at least two, the infimum of $V_T$ over those trajectories and horizons is $k+d^2$. Every finite trajectory satisfies $V_T\ge k+d^2+k/T$. The infimum can be approached with arbitrarily small constant learning rates and minibatch output gradients of norm at most one. If the output is scalar and every effective step has magnitude below one, the endpoint is unreachable.

Lean checks the finite-horizon lower bound, the scalar obstruction, the repeated perpendicular gradient pair, and the final cancellation. The limiting argument that the infimum equals $k+d^2$ is given below. [Lean proof](lean/LoRADrift.lean)

## Proof

Let $g_t$ be the gradient of the minibatch loss with respect to $x_tb_t$. One step with learning rate $s$ gives

$$
\Delta x_t=-s\, b_t^\top g_t,\qquad \Delta b_t=-s\,x_tg_t .
$$

In the difference of $x_t^2-\|b_t\|^2$ across one step, the first-order terms cancel. Since $b_T\ne0$ forces $x_T=0$, summing gives the exact identity

$$
V_T=k+d^2+\sum_{t=0}^{T-1}(\Delta x_t)^2.
$$

Cauchy–Schwarz bounds the last sum below by $(x_T-x_0)^2/T=k/T$.

For sharpness, take orthonormal output vectors $u,v$ and a sufficiently small $s>0$. Put $x_*=sd/2$ and choose $p=(d+\sqrt{d^2+4x_*^2})/2$, so $p-x_*^2/p=d$.

1. Starting from $(\sqrt{k},0)$, repeat $g=-u$ until $b=pu$, scaling the last gradient to land exactly. During this stage $x$ increases, while $x^2-\|b\|^2$ is multiplied by $1-s^2\|g\|^2$ at each step. Hence $x\le\sqrt{k+p^2}$ and each increment of $x$ is at most $sp$. The sum of its squared increments is at most $sp(\sqrt{k+p^2}-\sqrt{k})=O(s)$.
2. At $(x,pu)$, the gradient pair $v,-v$ takes the state exactly to $((1-s^2)x,pu)$. Repeat until $x=x_*$, scaling both gradients of the last pair by the same factor to hit the target. Only the second step of each pair changes $x$. These changes are monotone and each is at most $s^2\sqrt{k+p^2}$ in magnitude, so their squared sum is $O(s^2)$.
3. Set $g=x_*u/(sp)$. The last step gives $x_T=0$ and $b_T=(p-x_*^2/p)u=du$. Its contribution to the squared increments of $x$ is $x_*^2=O(s^2)$.

Thus $V_T\to k+d^2$ as $s\downarrow0$, for fixed $k,d$. To realize each prescribed gradient, use the nonnegative loss $\tfrac12\|y-(y_t-g_t)\|^2$ at the training output $y_t=x_tb_t$. The deterministic construction fixes the targets and their order in advance.

For scalar output, every step satisfies

$$
x_{t+1}^2-b_{t+1}^2=(1-s^2g_t^2)(x_t^2-b_t^2).
$$

When $|s g_t|<1$, the initial positive sign persists. The desired endpoint would make the difference $-d^2$. In continuous-time Euclidean gradient flow, $x^2-\|b\|^2$ is constant in every output dimension, so that limit also excludes the endpoint.

## Approximate agreement and training time

At any endpoint with $\|b_T\|=d>0$, the same cancellation gives $V_T=k+d^2-x_T^2+\sum_t(\Delta x_t)^2$. Thus a training write of norm at most $\varepsilon$ implies $|x_T|\le\varepsilon/d$ and

$$
V_T\ \ge\ k+d^2-\varepsilon^2/d^2 .
$$

If $\|g_t\|\le G$ and $|x_t|\le X$, then $V_T\le T s^2G^2X^2$. For exact agreement this requires $T\ge (k+d^2)/(s^2G^2X^2)$. The inverse-square scaling assumes $k,d,G,X$ fixed as $s$ varies. The explicit construction spends $\Theta(s^{-2}\log(1/s))$ steps contracting $x$ by repeated factors of $1-s^2$ until it is of order $s$. This leaves a gap between the necessary time bound and the time used by this construction.

## Weakly excited training inputs

Many activation vectors can span the entire input space while barely exciting some directions. The Atlas data cited here give no spectrum for the adapter inputs. The following conditional bound treats full-rank data without assuming an exact unseen direction.

Let each ordinary SGD step use one feature $z_t$ and output gradient $g_t$ evaluated at $b_t(a_t^\top z_t)$. Form the uncentered second moment $C=T^{-1}\sum_t z_tz_t^\top$ of those same features. Let $q$ be a unit eigenvector with eigenvalue $\lambda$, choose $a_0^\top q=1$, and write $B=\|b_T\|>0$. Suppose the final adapter write has root-mean-square norm at most $\varepsilon$ on these features, so $B^2 a_T^\top C a_T\le\varepsilon^2$. For $\lambda>0$ the final probe-direction write obeys $B|a_T^\top q|\le\varepsilon/\sqrt{\lambda}$. This is a static coverage bound, valid for any endpoint.

For a bound on movement during training, assume every eigenvalue on $q^\perp$ is at least $\mu>0$ and set

$$
L=s\sqrt{T\lambda\sum_t (b_t^\top g_t)^2},\qquad P=I-qq^\top .
$$

The factor update $\Delta a_t=-s(b_t^\top g_t)z_t$ and Cauchy–Schwarz give $|(a_T-a_0)^\top q|\le L$. The final write on $q$ is therefore between $B\max(0,1-L)$ and $B(1+L)$. The RMS assumption gives $\|P a_T\|^2\le\varepsilon^2/(\mu B^2)$. Expanding the squared factor norms as in the proof gives $V_T=\|a_0\|^2+B^2-\|a_T\|^2+\sum_t\|\Delta a_t\|^2$, hence

$$
V_T\ \ge\ \|P a_0\|^2+B^2-\frac{\varepsilon^2}{\mu B^2}-2L-L^2 .
$$

For $z_t=e_1$ in a two-dimensional input space and $q=e_2$, this recovers the approximate-agreement bound. For $\lambda>0$, the lower bound can be vacuous if $L$ is large or $\mu$ is small. Applying it to an Atlas run would require relating the observed features and minibatch updates to these hypotheses. Sharpness was proved only for the training-line endpoint.

## Label noise and prior work

The independent audit also tried ordinary label-noise SGD in the same toy adapter. With output dimension four, $k=1$, $s=0.05$, and $g_t=x_tb_t-\xi_t$ for independent standard Gaussian four-vectors $\xi_t$, the audit drew noise with NumPy’s `default_rng` for seeds 0–39 and used 7,999 updates per seed. Replaying that configuration gave median $|x_T|=0.057$, probe-write norm $0.163$, training-write norm $0.0086$, and per-run amplification ratio $17.6$ at the median. All 40 ratios exceeded two. In this model the ratio equals $1/|x_T|$ whenever both writes are nonzero. A large ratio can therefore coexist with small absolute drift. This observation concerns approximate agreement under one noise law, with unbounded Gaussian gradients.

Du, Hu and Lee establish the squared-norm balance invariant for homogeneous networks under gradient flow. Kunin et al. study how finite learning rates break such conservation laws. Kumar et al. analyze feature distortion in fine-tuning. These are antecedents to the proof and its motivation. [Du, Hu and Lee (2018)](https://arxiv.org/abs/1806.00900) · [Kunin et al. (2021)](https://arxiv.org/abs/2012.04728) · [Kumar et al. (2022)](https://arxiv.org/abs/2202.10054)

Blanc et al., Theorem 1, characterize local stability under label noise through an implicit regularizer near zero training error. Damian, Ma and Lee analyze convergence toward low-sharpness solutions under label-noise SGD. Li, Wang and Arora, Theorem 4.6 and Corollary 5.2, derive a limiting diffusion on a manifold of minimizers over order $s^{-2}$ updates and specialize it to label noise. These results give prior explanations for long-timescale drift. The distinct comparison still requiring a novelty check is the optimization over finite trajectories of $V_T$ at a prescribed endpoint, including the scalar versus vector reachability condition. [Blanc et al. (2020)](https://proceedings.mlr.press/v125/blanc20a.html) · [Damian, Ma and Lee (2021)](https://arxiv.org/abs/2106.06530) · [Li, Wang and Arora (2022)](https://arxiv.org/abs/2110.06914)

## Interpretation and open question

The price $V_T$ uses the stated factor initialization and parameterization. It measures movement of one adapter factor. The theorem concerns exact agreement of one layer's write on its training span. Equal task pass rates, equal sampled answers, and agreement of a whole model's outputs are weaker observations. The constructed minibatch ordering supplies an existence result and gives no probability estimate for ordinary training.

AdamW's factor updates need not cancel the first-order terms in this proof, and earlier layers can change the input to the adapter. The [AdamW follow-up](adamw-monitor-logs.md) tests whether scalar training logs can certify continued detection of failures and gives a counterexample and a direct paired measurement.
