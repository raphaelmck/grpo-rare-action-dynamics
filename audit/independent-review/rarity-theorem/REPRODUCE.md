# Reproducing the checks

CPU only. Run from `audit/independent-review/rarity-theorem/checks/` with the project environment and a C++17 compiler.

    PY=../../../../.venv/bin/python
    for i in 1_algebra 2_exponents 3_kl 4_stochastic 5_spikes 6_loss 7_constants 8_critical; do
      $PY -B c$i.py > ../results/c${i%%_*}.txt
    done

| Script | Checks | Output |
|---|---|---|
| [c1_algebra.py](checks/c1_algebra.py) | Sampled gradient against all 3⁸ sequences, Gram reduction, cumulative identity | [c1](results/c1.txt) |
| [c2_exponents.py](checks/c2_exponents.py) | Flow exponents: λ sweep, C<B, λ≥1, several competitors, general Gram, natural gradient, infinite group | [c2](results/c2.txt) |
| [c3_kl.py](checks/c3_kl.py) | KL clock, scale function, negative λ, accessible-rarity slopes | [c3](results/c3.txt) |
| [c4_stochastic.py](checks/c4_stochastic.py) | Sampled runs: geometry, fixed steps up to 3, competitors, noise, group size, early/late probabilities | [c4](results/c4.txt) |
| [c5_spikes.py](checks/c5_spikes.py) | Whether sampled k3 spikes trap runs | [c5](results/c5.txt) |
| [c6_loss.py](checks/c6_loss.py) | Probability of never drawing M again for λ>1 (60 paths per cell) | [c6](results/c6.txt) |
| [c7_constants.py](checks/c7_constants.py) | Closed-form constant and I(k) for four geometries | [c7](results/c7.txt) |
| [c8_critical.py](checks/c8_critical.py) | *Post-verdict*: critical-slope limit law from `generality/` | [c8](results/c8.txt) |

- [model.py](checks/model.py) and [sim.cpp](checks/sim.cpp) were written from the model definition, without reusing project code. As a cross-check, my sampled medians at ρ=.005 are 230.8 (κ=0) and 169.2 (κ=.1); the project reports 231.78 and 167.89.
- Seeds are fixed. Random streams from the C++ standard library distributions can differ between compilers, so expect agreement within Monte Carlo error, not identical digits.
- Two early errors in my own scripts were fixed before these outputs: a root-finding failure near takeoff, and a misplaced factor in my formula for T_*. The project's formula was right.
- The scripts do not cover the formal proof steps, which were checked by hand.

**Integrity.** [reviewed_sha256.txt](results/reviewed_sha256.txt) hashes the reviewed files, [generality_sha256.txt](results/generality_sha256.txt) the post-verdict reading, and initial_verdict_sha256.txt (external record) the frozen verdict.
