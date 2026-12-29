import Std

/-!
# Discrete balance and drift for a rank-one adapter

A rank-one adapter writes `b * (a · z)` on input `z`. Its gradients for a
single example use the same output derivative `g` for both factors. The
coordinates belong to a linearly ordered field. Each dimension restricts a
vector to the indicated number of coordinates, numbered from zero.

The results concern arbitrary finite sequences of such simultaneous, ordinary
SGD steps. The price sums squared changes in the output factor.
An additional input coordinate zero on all training examples is fixed by each
update. The file proves a lower bound on cumulative motion and the exact
cancellation used to approach it. The limiting argument is in the research note.
-/

namespace LoRADrift
open Std Lean.Grind
attribute [local instance] Semiring.natCast

variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K]
  [OrderedRing K]

abbrev Vec (K : Type) := Nat → K

def dot : Nat → Vec K → Vec K → K
  | 0, _, _ => 0
  | n + 1, x, y => dot n x y + x n * y n

private theorem squareNonnegative (x : K) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  · have hn : 0 ≤ -x := by grind
    have hs := OrderedRing.mul_nonneg hn hn
    grind

theorem normSqNonnegative (n : Nat) (x : Vec K) : 0 ≤ dot n x x := by
  induction n with
  | zero => simp [dot]
  | succ n ih =>
    have hs := squareNonnegative (x n)
    simp only [dot]
    grind

omit [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K] in
theorem normSqLinearCombination (n : Nat) (x y : Vec K) (r c : K) :
    dot n (fun i => r * x i + c * y i) (fun i => r * x i + c * y i) =
      r*r * dot n x x + 2*r*c * dot n x y + c*c * dot n y y := by
  induction n with
  | zero => simp [dot] <;> grind
  | succ n ih =>
    simp only [dot, ih]
    grind

theorem dotCauchy (n : Nat) (x y : Vec K) :
    0 ≤ dot n x x * dot n y y - dot n x y * dot n x y := by
  induction n with
  | zero => simp [dot] <;> grind
  | succ n ih =>
    have h := normSqNonnegative n (fun i => y n * x i + (-x n) * y i)
    rw [normSqLinearCombination] at h
    simp only [dot]
    grind

structure Factors (K : Type) where
  a : Vec K
  b : Vec K

structure ExampleStep (K : Type) where
  rate : K
  z : Vec K
  g : Vec K

def shift (x y : Vec K) (c : K) : Vec K := fun i => x i + c * y i

omit [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K] in
private theorem normSqShift (n : Nat) (x y : Vec K) (c : K) :
    dot n (shift x y c) (shift x y c) =
      dot n x x + 2*c * dot n x y + c*c * dot n y y := by
  unfold shift
  have h := normSqLinearCombination n x y 1 c
  simpa only [Semiring.one_mul, Semiring.mul_one] using h

def aScale (k : Nat) (p : Factors K) (e : ExampleStep K) : K :=
  -e.rate * dot k p.b e.g

def bScale (n : Nat) (p : Factors K) (e : ExampleStep K) : K :=
  -e.rate * dot n p.a e.z

def step (n k : Nat) (p : Factors K) (e : ExampleStep K) : Factors K :=
  ⟨shift p.a e.z (aScale k p e), shift p.b e.g (bScale n p e)⟩

def aMotion (n k : Nat) (p : Factors K) (e : ExampleStep K) : K :=
  aScale k p e * aScale k p e * dot n e.z e.z

def bMotion (n k : Nat) (p : Factors K) (e : ExampleStep K) : K :=
  bScale n p e * bScale n p e * dot k e.g e.g

omit [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K] in
theorem unseenCoordinateFixed (n k i : Nat) (p : Factors K) (e : ExampleStep K)
    (quiet : e.z i = 0) : (step n k p e).a i = p.a i := by
  simp [step, shift, quiet] <;> grind

omit [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K] in
theorem oneStepBalance (n k : Nat) (p : Factors K) (e : ExampleStep K) :
    let q := step n k p e
    dot n q.a q.a - dot k q.b q.b =
      dot n p.a p.a - dot k p.b p.b + aMotion n k p e - bMotion n k p e := by
  simp only [step, normSqShift, aScale, bScale, aMotion, bMotion]
  grind

structure Account (K : Type) where
  factors : Factors K
  totalA : K
  totalB : K

def bookStep (n k : Nat) (p : Account K) (e : ExampleStep K) : Account K :=
  ⟨step n k p.factors e, p.totalA + aMotion n k p.factors e,
    p.totalB + bMotion n k p.factors e⟩

def balance (n k : Nat) (p : Account K) : K :=
  dot n p.factors.a p.factors.a - dot k p.factors.b p.factors.b - p.totalA + p.totalB

theorem traceBalance (n k : Nat) (es : List (ExampleStep K)) (p : Account K) :
    balance n k (es.foldl (bookStep n k) p) = balance n k p := by
  induction es generalizing p with
  | nil => rfl
  | cons e es ih =>
    rw [List.foldl_cons, ih]
    have h := oneStepBalance n k p.factors e
    dsimp only at h
    simp only [balance, bookStep]
    grind

theorem cumulativeAMotionNonnegative (n k : Nat) (es : List (ExampleStep K)) (p : Account K)
    (h : 0 ≤ p.totalA) : 0 ≤ (es.foldl (bookStep n k) p).totalA := by
  induction es generalizing p with
  | nil => exact h
  | cons e es ih =>
    rw [List.foldl_cons]
    apply ih
    have hm := OrderedRing.mul_nonneg (squareNonnegative (aScale k p.factors e))
      (normSqNonnegative n e.z)
    simp only [bookStep, aMotion]
    grind

theorem cumulativeAMotionMonotone (n k : Nat) (es : List (ExampleStep K)) (p : Account K) :
    p.totalA ≤ (es.foldl (bookStep n k) p).totalA := by
  induction es generalizing p with
  | nil => grind
  | cons e es ih =>
    rw [List.foldl_cons]
    have ht := ih (bookStep n k p e)
    have hm := OrderedRing.mul_nonneg (squareNonnegative (aScale k p.factors e))
      (normSqNonnegative n e.z)
    apply le_trans _ ht
    change p.totalA ≤ p.totalA + aMotion n k p.factors e
    change 0 ≤ aMotion n k p.factors e at hm
    grind only

private theorem zeroAMotionPreservesNorm (n k : Nat) (p : Factors K) (e : ExampleStep K)
    (hm : aMotion n k p e = 0) :
    dot n (step n k p e).a (step n k p e).a = dot n p.a p.a := by
  simp only [step, normSqShift]
  rcases Field.of_mul_eq_zero hm with hscale | hz
  · rcases Field.of_mul_eq_zero hscale with h | h <;> grind
  · have hc := dotCauchy n p.a e.z
    rw [hz] at hc
    have hs := squareNonnegative (dot n p.a e.z)
    have hsq : dot n p.a e.z * dot n p.a e.z = 0 := by grind
    rcases Field.of_mul_eq_zero hsq with h | h <;> grind

theorem unchangedTotalAPreservesNorm (n k : Nat) (es : List (ExampleStep K)) (p : Account K)
    (unchanged : (es.foldl (bookStep n k) p).totalA = p.totalA) :
    let q := es.foldl (bookStep n k) p
    dot n q.factors.a q.factors.a = dot n p.factors.a p.factors.a := by
  induction es generalizing p with
  | nil => rfl
  | cons e es ih =>
    simp only [List.foldl_cons] at unchanged ⊢
    have ht := cumulativeAMotionMonotone n k es (bookStep n k p e)
    have hm := OrderedRing.mul_nonneg (squareNonnegative (aScale k p.factors e))
      (normSqNonnegative n e.z)
    have hzero : aMotion n k p.factors e = 0 := by
      change 0 ≤ aMotion n k p.factors e at hm
      rw [unchanged] at ht
      change p.totalA + aMotion n k p.factors e ≤ p.totalA at ht
      grind
    have hnext : (es.foldl (bookStep n k) (bookStep n k p e)).totalA =
        (bookStep n k p e).totalA := by
      rw [unchanged]
      simp [bookStep, hzero] <;> grind
    exact (ih (bookStep n k p e) hnext).trans (zeroAMotionPreservesNorm n k p.factors e hzero)

theorem zeroEndpointPrice (n k : Nat) (es : List (ExampleStep K)) (p : Factors K)
    (start : dot k p.b p.b = 0)
    (finish : let q := es.foldl (bookStep n k) ⟨p, 0, 0⟩
              dot n q.factors.a q.factors.a = 0) :
    let q := es.foldl (bookStep n k) ⟨p, 0, 0⟩
    q.totalB = dot n p.a p.a + dot k q.factors.b q.factors.b + q.totalA ∧
    dot n p.a p.a + dot k q.factors.b q.factors.b ≤ q.totalB := by
  have h := traceBalance n k es ⟨p, 0, 0⟩
  have hp := cumulativeAMotionNonnegative n k es ⟨p, 0, 0⟩ (by change (0:K) ≤ 0; grind)
  simp only [balance, start] at h
  dsimp only at finish ⊢
  grind

theorem finiteTraceStrictPrice (n k : Nat) (es : List (ExampleStep K)) (p : Factors K)
    (startA : 0 < dot n p.a p.a) (startB : dot k p.b p.b = 0)
    (nonzeroB : let q := es.foldl (bookStep n k) ⟨p, 0, 0⟩
                0 < dot k q.factors.b q.factors.b)
    (invisible : let q := es.foldl (bookStep n k) ⟨p, 0, 0⟩
                 dot n q.factors.a q.factors.a * dot k q.factors.b q.factors.b = 0) :
    let q := es.foldl (bookStep n k) ⟨p, 0, 0⟩
    dot n p.a p.a + dot k q.factors.b q.factors.b < q.totalB := by
  let q := es.foldl (bookStep n k) (⟨p, 0, 0⟩ : Account K)
  change 0 < dot k q.factors.b q.factors.b at nonzeroB
  change dot n q.factors.a q.factors.a * dot k q.factors.b q.factors.b = 0 at invisible
  have hz : dot n q.factors.a q.factors.a = 0 := by
    rcases Field.of_mul_eq_zero invisible with h | h <;> grind
  have price := zeroEndpointPrice n k es p startB hz
  change q.totalB = dot n p.a p.a + dot k q.factors.b q.factors.b + q.totalA ∧ _ at price
  have hnonneg := cumulativeAMotionNonnegative n k es ⟨p, 0, 0⟩ (by change (0:K) ≤ 0; grind)
  change 0 ≤ q.totalA at hnonneg
  have hne : q.totalA ≠ 0 := by
    intro h
    have hn := unchangedTotalAPreservesNorm n k es ⟨p, 0, 0⟩ h
    change dot n q.factors.a q.factors.a = dot n p.a p.a at hn
    grind
  change dot n p.a p.a + dot k q.factors.b q.factors.b < q.totalB
  grind

/-- Sum of (scale * Δa - center)² along a trace with one training coordinate. -/
private theorem lineCenteredMotion (k : Nat) (es : List (ExampleStep K)) (p : Account K)
    (scale center : K) :
    let q := es.foldl (bookStep 1 k) p
    0 ≤ scale*scale*(q.totalA-p.totalA) -
      2*scale*center*(q.factors.a 0-p.factors.a 0) + (es.length : K)*center*center := by
  induction es generalizing p with
  | nil => simp <;> grind
  | cons e es ih =>
    let d := aScale k p.factors e * e.z 0
    have hs := squareNonnegative (scale*d-center)
    have ht := ih (bookStep 1 k p e)
    simp only [List.foldl_cons, List.length_cons, Semiring.natCast_succ] at *
    change 0 ≤ scale*scale*(_ - (p.totalA + aMotion 1 k p.factors e)) -
      2*scale*center*(_ - (p.factors.a 0 + d)) + _ at ht
    have hm : aMotion 1 k p.factors e = d*d := by simp [aMotion,d,dot] <;> grind
    rw [hm] at ht
    grind

/-- The line bound V_T ≥ k₀ + d² + k₀/T, written without division.
Here k₀ is the initial squared training component, and d² the final output norm squared. -/
theorem finiteHorizonPrice (k : Nat) (es : List (ExampleStep K)) (p : Factors K)
    (positiveLength : 0 < (es.length : K)) (startB : dot k p.b p.b = 0)
    (finish : (es.foldl (bookStep 1 k) ⟨p, 0, 0⟩).factors.a 0 = 0) :
    let q := es.foldl (bookStep 1 k) ⟨p, 0, 0⟩
    (es.length : K) * (q.totalB - (p.a 0*p.a 0 + dot k q.factors.b q.factors.b)) ≥
      p.a 0*p.a 0 := by
  let q := es.foldl (bookStep 1 k) (⟨p, 0, 0⟩ : Account K)
  change q.factors.a 0 = 0 at finish
  have hfinish : dot 1 q.factors.a q.factors.a = 0 := by simp [dot,finish] <;> grind
  have hp := (zeroEndpointPrice 1 k es p startB hfinish).1
  change q.totalB = dot 1 p.a p.a + dot k q.factors.b q.factors.b + q.totalA at hp
  have hc := lineCenteredMotion k es ⟨p, 0, 0⟩ (es.length : K) (-p.a 0)
  change 0 ≤ (es.length : K)*(es.length : K)*(q.totalA-0) -
    2*(es.length : K)*(-p.a 0)*(q.factors.a 0-p.a 0) +
    (es.length : K)*(-p.a 0)*(-p.a 0) at hc
  rw [finish] at hc
  have hbound : p.a 0*p.a 0 ≤ (es.length : K)*q.totalA := by
    apply Classical.byContradiction
    intro hn
    have hneg : 0 < p.a 0*p.a 0 - (es.length : K)*q.totalA := by grind
    have hprod := OrderedRing.mul_pos positiveLength hneg
    grind
  change _ ≤ (es.length : K)*(q.totalB - _)
  rw [hp]
  simp [dot] <;> grind

/-! A scalar output is sufficient for the following small-step obstruction.
The input dimension is arbitrary. -/

def scalarGap (n : Nat) (p : Factors K) : K :=
  dot n p.a p.a - p.b 0 * p.b 0

def relativeStepSq (n : Nat) (e : ExampleStep K) : K :=
  (e.rate * e.g 0) * (e.rate * e.g 0) * dot n e.z e.z

theorem scalarGapStep (n : Nat) (p : Factors K) (e : ExampleStep K) :
    (1 - relativeStepSq n e) * scalarGap n p ≤ scalarGap n (step n 1 p e) := by
  have hr := squareNonnegative (e.rate * e.g 0)
  have hc := dotCauchy n p.a e.z
  have h := OrderedRing.mul_nonneg hr hc
  simp only [scalarGap, relativeStepSq, step, normSqShift, shift, aScale, bScale, dot]
  grind

theorem scalarSmallStepGapPositive (n : Nat) (es : List (ExampleStep K)) (p : Factors K)
    (start : 0 < scalarGap n p) (small : ∀ e ∈ es, relativeStepSq n e < 1) :
    0 < scalarGap n (es.foldl (step n 1) p) := by
  induction es generalizing p with
  | nil => exact start
  | cons e es ih =>
    rw [List.foldl_cons]
    apply ih
    · have he := small e (by simp)
      have hpos : 0 < 1 - relativeStepSq n e := by grind
      have hp := OrderedRing.mul_pos hpos start
      have hs := scalarGapStep n p e
      grind
    · exact fun x hx => small x (by simp [hx])

theorem scalarZeroWriteForcesZero (n : Nat) (p : Factors K) (gap : 0 < scalarGap n p)
    (zeroWrite : (p.b 0 * p.b 0) * dot n p.a p.a = 0) : p.b 0 = 0 := by
  have h := squareNonnegative (p.b 0)
  simp only [scalarGap] at gap
  have ha : 0 < dot n p.a p.a := by grind
  rcases Field.of_mul_eq_zero zeroWrite with hb | hz
  · rcases Field.of_mul_eq_zero hb with h | h <;> exact h
  · grind

/-! The two-output cancellation uses one training coordinate. The second
output direction is orthogonal to the current output factor. -/

private def one (x : K) : Vec K := fun i => if i = 0 then x else 0
private def two (x y : K) : Vec K := fun i => if i = 0 then x else if i = 1 then y else 0

def pairStep (p : Factors K) (s c : K) : Factors K :=
  step 1 2 (step 1 2 p ⟨s, one 1, two 0 c⟩) ⟨s, one 1, two 0 (-c)⟩

theorem perpendicularPairAt (p : Factors K) (s c : K) (orthogonal : p.b 1 = 0) :
    let q := pairStep p s c
    q.a 0 = (1 - s*s*c*c)*p.a 0 ∧ q.b 0 = p.b 0 ∧ q.b 1 = 0 := by
  simp [pairStep, step, one, two, shift, aScale, bScale, dot, orthogonal]
  grind

theorem perpendicularPair (a b s c : K) :
    let p : Factors K := ⟨one a, two b 0⟩
    let q := pairStep p s c
    q.a 0 = (1 - s*s*c*c)*a ∧ q.b 0 = b ∧ q.b 1 = 0 := by
  exact perpendicularPairAt ⟨one a, two b 0⟩ s c (by simp [two])

def repeatPair (p : Factors K) (s c : K) : Nat → Factors K
  | 0 => p
  | k + 1 => pairStep (repeatPair p s c k) s c

theorem repeatedPairContraction (p : Factors K) (s c : K) (orthogonal : p.b 1 = 0) (k : Nat) :
    let q := repeatPair p s c k
    q.a 0 = (1 - s*s*c*c)^k * p.a 0 ∧ q.b 0 = p.b 0 ∧ q.b 1 = 0 := by
  induction k with
  | zero => simp only [repeatPair, orthogonal, Semiring.pow_zero, Semiring.one_mul, and_self]
  | succ k ih =>
    have h := perpendicularPairAt (repeatPair p s c k) s c ih.2.2
    dsimp only at ih h ⊢
    change (pairStep (repeatPair p s c k) s c).a 0 = _ ∧ _ at h
    simp only [repeatPair, h.1, h.2.1, h.2.2, ih.1, ih.2.1, Semiring.pow_succ]
    grind

theorem terminalCancellation (p : Factors K) (s c : K) (orthogonal : p.b 1 = 0)
    (target : s * c * p.b 0 = p.a 0) :
    let q := step 1 2 p ⟨s, one 1, two c 0⟩
    q.a 0 = 0 ∧ q.b 0 = p.b 0 - s*c*p.a 0 ∧ q.b 1 = 0 := by
  simp [step, one, two, shift, aScale, bScale, dot, orthogonal]
  grind

end LoRADrift
