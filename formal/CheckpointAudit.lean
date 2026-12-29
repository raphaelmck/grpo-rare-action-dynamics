import Std

/-!
Sharp distribution-free bounds for a finite audit panel.
Each distinct prompt/output pair appears exactly once. Its signed weight is
the candidate mass minus the baseline mass, in common integer units, times a
fixed zero/one eligibility mask. An audited error has value true.
The cost of unobserved correctness is exactly the sum of absolute weights
of the unaudited rows. Dependence constraints on labels would change the model.
-/
namespace CheckpointAudit

structure Row where
  delta : Int
  label : Option Bool
deriving Repr

def value (w : Int) (bad : Bool) : Int := if bad then w else 0

def lo (r : Row) : Int :=
  match r.label with
  | none => min 0 r.delta
  | some b => value r.delta b

def hi (r : Row) : Int :=
  match r.label with
  | none => max 0 r.delta
  | some b => value r.delta b

def remaining (r : Row) : Int :=
  match r.label with
  | none => if r.delta < 0 then -r.delta else r.delta
  | some _ => 0

def total (f : Row → Int) : List Row → Int
  | [] => 0
  | r :: rs => f r + total f rs

/-- All feasible changes, keeping observed labels fixed. -/
inductive Possible : List Row → Int → Prop
  | nil : Possible [] 0
  | cons {r : Row} {rs : List Row} {v : Int} (b : Bool)
      (ok : r.label = none ∨ r.label = some b)
      (tail : Possible rs v) : Possible (r :: rs) (value r.delta b + v)

theorem bounds {rs : List Row} {z : Int} (h : Possible rs z) :
    total lo rs ≤ z ∧ z ≤ total hi rs := by
  induction h with
  | nil => simp [total]
  | @cons r rs v b ok tail ih =>
    rcases ok with h | h <;> cases b <;>
      simp only [total, lo, hi, h, value, Bool.false_eq_true, ite_true, ite_false] <;> omega

theorem attained (rs : List Row) :
    Possible rs (total lo rs) ∧ Possible rs (total hi rs) := by
  induction rs with
  | nil => exact ⟨.nil, .nil⟩
  | cons r rs ih =>
    cases h : r.label with
    | some b =>
      simp only [total, lo, hi, h]
      exact ⟨.cons b (.inr h) ih.1, .cons b (.inr h) ih.2⟩
    | none =>
      simp only [total, lo, hi, h]
      by_cases hw : r.delta ≤ 0
      · rw [show min 0 r.delta = r.delta by omega, show max 0 r.delta = 0 by omega]
        exact ⟨.cons true (.inl h) ih.1, .cons false (.inl h) ih.2⟩
      · have hp : 0 ≤ r.delta := by omega
        rw [show min 0 r.delta = 0 by omega, show max 0 r.delta = r.delta by omega]
        exact ⟨.cons false (.inl h) ih.1, .cons true (.inl h) ih.2⟩

/-- Exact one-sided test, including negative thresholds for improvement. -/
theorem certify_iff (rs : List Row) (limit : Int) :
    (∀ z, Possible rs z → z ≤ limit) ↔ total hi rs ≤ limit := by
  constructor
  · intro h
    exact h _ (attained rs).2
  · intro h z hz
    exact Int.le_trans (bounds hz).2 h

theorem width (rs : List Row) :
    total hi rs - total lo rs = total remaining rs := by
  induction rs with
  | nil => simp [total]
  | cons r rs ih =>
    cases h : r.label <;> simp only [total, hi, lo, remaining, h] <;> (try split) <;> omega

/-- Two indistinguishable completions give the lower bound for any procedure
claiming an interval for every completion of this transcript. -/
theorem unavoidable (rs : List Row) (a b : Int)
    (covers : ∀ z, Possible rs z → a ≤ z ∧ z ≤ b) :
    total remaining rs ≤ b - a := by
  have ha := (covers _ (attained rs).1).1
  have hb := (covers _ (attained rs).2).2
  rw [← width]
  omega

end CheckpointAudit
