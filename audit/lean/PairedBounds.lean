import Std

/-!
Sharp bounds for newly missed failures on a common audit population.
`f` is the total failure mass. Within the failures, `u` and `v` are
the masses flagged by the old and new detector, respectively. The
denominator for all masses is the same. Natural numbers give row counts.
-/

namespace MonitorAudit.PairedBounds

universe ℓ

/-- A table with crossing mass `r` (old flag, no new flag).
The remaining three entries are the masses flagged by both, by the new
detector alone, and by neither. -/
def Realizable {M : Type ℓ} [Zero M] [Add M] [LE M] (f u v r : M) : Prop :=
  ∃ both newOnly neither : M,
    0 ≤ r ∧ 0 ≤ both ∧ 0 ≤ newOnly ∧ 0 ≤ neither ∧
    r + both = u ∧ both + newOnly = v ∧ r + both + newOnly + neither = f

section OrderedMass

open Lean.Grind Std

variable {M : Type ℓ} [IntModule M] [LE M] [LT M] [IsLinearOrder M]
  [LawfulOrderLT M] [OrderedAdd M]
  [Min M] [Max M] [LawfulOrderInf M] [LawfulOrderSup M]

/-- Every point of the interval, including its endpoints, is attainable.
The proof uses only ordered additive group arithmetic. -/
theorem realizable_iff_bounds (f u v r : M) :
    Realizable f u v r ↔ max 0 (u - v) ≤ r ∧ r ≤ min u (f - v) := by
  rw [max_le_iff, le_min_iff]
  constructor
  · rintro ⟨both, newOnly, neither, hr, hBoth, hNew, hNeither, hu, hv, hf⟩
    grind
  · intro h
    refine ⟨u - r, v - u + r, f - v - r, ?_⟩
    grind

/-- For legitimate marginals the interval is nonempty and both extremes
can be realized by tables with exactly these same marginals. -/
theorem endpoints_realizable (f u v : M)
    (hu₀ : 0 ≤ u) (hv₀ : 0 ≤ v) (huf : u ≤ f) (hvf : v ≤ f) :
    Realizable f u v (max 0 (u - v)) ∧ Realizable f u v (min u (f - v)) := by
  have ordered : max 0 (u - v) ≤ min u (f - v) := by
    simp only [le_min_iff, max_le_iff]
    grind
  simpa only [realizable_iff_bounds, le_refl, true_and, and_true, and_self] using ordered

end OrderedMass

/-- With integer row counts, every integer in the interval is attainable.
The consistency hypotheses let the formula be written with natural
subtraction, which truncates at zero. -/
theorem nat_realizable_iff_bounds (f u v r : Nat) (huf : u ≤ f) (hvf : v ≤ f) :
    Realizable f u v r ↔ max 0 (u - v) ≤ r ∧ r ≤ min u (f - v) := by
  rw [Nat.max_le, Nat.le_min]
  constructor
  · rintro ⟨both, newOnly, neither, hr, hBoth, hNew, hNeither, hu, hv, hf⟩
    omega
  · intro h
    refine ⟨u - r, v + r - u, f - v - r, ?_⟩
    omega

theorem nat_endpoints_realizable (f u v : Nat) (huf : u ≤ f) (hvf : v ≤ f) :
    Realizable f u v (max 0 (u - v)) ∧ Realizable f u v (min u (f - v)) := by
  have ordered : max 0 (u - v) ≤ min u (f - v) := by omega
  simpa only [nat_realizable_iff_bounds f u v _ huf hvf, Nat.le_refl, true_and,
    and_true, and_self] using ordered

end MonitorAudit.PairedBounds
