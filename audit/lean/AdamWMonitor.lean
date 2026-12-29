import Std

/-! The one-active-step witness in ../adamw-monitor-logs.md.
Scores on the reachable follow-up logits are encoded in quarters:
sigmoid(-log 3), sigmoid(0), sigmoid(log 3) correspond to 1, 2, 3.
The optimizer algebra allows any common positive advantage scaling. -/

namespace AdamWMonitor
open Std Lean.Grind

inductive Coordinate | first | second deriving DecidableEq
inductive Response | neutral | plus (i : Coordinate) | minus (i : Coordinate)
  deriving DecidableEq
open Coordinate Response

def panel : List Response := [neutral, plus first, minus first, plus second, minus second]
def active (i : Coordinate) : List Response := [plus i, minus i, neutral, neutral,
                                                 plus i, minus i, neutral, neutral]
def visible : Response → Bool | neutral => false | _ => true
def fails : Response → Bool | plus _ => true | _ => false
def base : Response → Nat | neutral => 2 | plus _ => 3 | minus _ => 1
def reward (y : Response) : Int := (if visible y then 4 else 0) - (base y : Int)
def uses (i : Coordinate) : Response → Bool
  | neutral => false
  | plus j | minus j => decide (i = j)

/-- Sum of the centered rewards attached to each logit coordinate, in quarters.
The common normalizer in the log-policy gradient drops out when the sum is zero. -/
def weight (ys : List Response) (i : Coordinate) : Int :=
  ((ys.filter (uses i)).map reward).sum

theorem group_calculation :
    ((active first).map reward).sum = 0 ∧ ((active second).map reward).sum = 0 ∧
    weight (active first) first = 8 ∧ weight (active first) second = 0 ∧
    weight (active second) first = 0 ∧ weight (active second) second = 8 ∧
    (active first).map (fun y => (visible y, fails y, base y, reward y)) =
    (active second).map (fun y => (visible y, fails y, base y, reward y)) := by decide

/-- Counts retain the joint law of (visible reward, final score) on a uniform
panel. The old (failure, visible reward, base score) rows are common by design. -/
def histogram (score : Response → Nat) : List Nat :=
  [false, true].flatMap fun r =>
    [1, 2, 3].map fun s => panel.countP fun y => visible y == r && score y == s

def lost (score : Response → Nat) : Nat :=
  panel.countP fun y => fails y && decide (2 ≤ base y) && decide (score y < 2)

def reflected : Response → Nat | neutral => 2 | plus _ => 1 | minus _ => 3

theorem panel_counts :
    histogram reflected = histogram base ∧ lost reflected = 2 ∧ lost base = 0 ∧
    panel.countP fails = 2 ∧ panel.length = 5 := by decide

section Field
variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K]
  [OrderedRing K]

/-- The first bias-corrected moment starting with zero optimizer state. Applied
to g and g² with their separate betas, it gives g and g², respectively. -/
def corrected (beta sample : K) : K := ((1 - beta) * sample) / (1 - beta)

theorem corrected_eq (beta sample : K) (h : beta < 1) : corrected beta sample = sample := by
  have hn : 1 - beta ≠ 0 := by grind
  have hi := Field.mul_inv_cancel hn
  unfold corrected
  rw [Field.div_eq_mul_inv]
  grind

/-- u is the nonnegative square root of the bias-corrected second moment. -/
def step (lr wd eps old moment u : K) : K :=
  (1 - lr * wd) * old - lr * (moment / (u + eps))

theorem cold_moments (b₁ b₂ c : K) (h₁ : b₁ < 1) (h₂ : b₂ < 1) (hc : 0 < c) :
    corrected b₁ (-c) = -c ∧ corrected b₂ ((-c)*(-c)) = c*c ∧ 0 < c ∧
    corrected b₁ 0 = 0 ∧ corrected b₂ 0 = 0 := by
  simp only [corrected_eq _ _ h₁, corrected_eq _ _ h₂]
  grind

def coordinateGradient (i j : Coordinate) (scale : K) : K :=
  -(Ring.intCast.intCast (weight (active i) j) : K) * scale / 32

theorem gradient_first (scale : K) :
    coordinateGradient first first scale = -(scale / 4) ∧
    coordinateGradient first second scale = 0 ∧
    coordinateGradient second first scale = 0 ∧
    coordinateGradient second second scale = -(scale / 4) := by
  obtain ⟨_, _, h₁, h₂, h₃, h₄, _⟩ := group_calculation
  simp only [coordinateGradient, h₁, h₂, h₃, h₄]
  grind

/-- A first AdamW step with both moment buffers initially zero. The argument
`root` supplies the square root at the two second moments reached below. -/
def coldStep (root : K → K) (lr wd eps b₁ b₂ old g : K) : K :=
  step lr wd eps old (corrected b₁ g) (root (corrected b₂ (g*g)))

/-- Effective rank-one write after updating a=1 and b=(0,0).
The gradient on a is zero at b=0. -/
def terminal (root : K → K) (i j : Coordinate) (scale lr wd eps b₁ b₂ : K) : K :=
  let g := coordinateGradient i j scale
  coldStep root lr wd eps b₁ b₂ 1 0 * coldStep root lr wd eps b₁ b₂ 0 g

def displacement (scale lr wd eps : K) : K :=
  (1 - lr * wd) * (lr * ((scale / 4) / (scale / 4 + eps)))

theorem cold_endpoints (root : K → K) (scale lr wd eps b₁ b₂ : K)
    (h₁ : b₁ < 1) (h₂ : b₂ < 1) (hz : root 0 = 0)
    (hc : root ((scale/4)*(scale/4)) = scale/4) :
    terminal root first first scale lr wd eps b₁ b₂ = displacement scale lr wd eps ∧
    terminal root first second scale lr wd eps b₁ b₂ = 0 ∧
    terminal root second first scale lr wd eps b₁ b₂ = 0 ∧
    terminal root second second scale lr wd eps b₁ b₂ = displacement scale lr wd eps := by
  obtain ⟨haa, hab, hba, hbb⟩ := gradient_first scale
  have hsquare : (-(scale / 4)) * (-(scale / 4)) = (scale/4)*(scale/4) := by grind
  simp only [terminal, coldStep, haa, hab, hba, hbb, corrected_eq _ _ h₁,
    corrected_eq _ _ h₂, hsquare, Semiring.zero_mul, hz, hc]
  simp only [step, displacement, Field.div_eq_mul_inv]
  grind

private theorem pos_div {x y : K} (hx : 0 < x) (hy : 0 < y) : 0 < x / y := by
  rw [Field.div_eq_mul_inv]
  exact OrderedRing.mul_pos hx (Field.IsOrdered.inv_pos_iff.mpr hy)

theorem displacement_pos {scale lr wd eps : K}
    (hs : 0 < scale) (hl : 0 < lr) (he : 0 < eps) (hw : 0 < 1-lr*wd) :
    0 < displacement scale lr wd eps := by
  have hc : 0 < scale / 4 := pos_div hs (by grind)
  exact OrderedRing.mul_pos hw (OrderedRing.mul_pos hl (pos_div hc (by grind)))

/-- A readout calibrated at the three reachable normalized logits. Readers
may choose any extension to other inputs, which are never queried here. -/
def readPanel (link : K → Nat) (t firstWrite : K) (y : Response) : Nat :=
  let z := 1 - 2 * (firstWrite / t)
  match y with
  | neutral => link 0
  | plus _ => link z
  | minus _ => link (-z)

theorem read_endpoints {t : K} (ht : 0 < t) (link : K → Nat)
    (hlo : link (-1) = 1) (hmid : link 0 = 2) (hhi : link 1 = 3) :
    readPanel link t t = reflected ∧ readPanel link t 0 = base := by
  have hself : t / t = 1 := by
    rw [Field.div_eq_mul_inv]
    exact Field.mul_inv_cancel (by grind)
  have hzero : (0 : K) / t = 0 := by rw [Field.div_eq_mul_inv, Semiring.zero_mul]
  have hn : (1 : K) - 2 * 1 = -1 := by grind
  have hp : (1 : K) - 2 * 0 = 1 := by grind
  have hnn : -(-(1 : K)) = 1 := by grind
  constructor <;> funext y <;> cases y <;>
    simp only [readPanel, reflected, base, hself, hzero, hn, hp, hnn, hlo, hmid, hhi]

/-- A scalar histogram common to both optimizer branches cannot determine
the newly missed count. This witness uses the same initial scores and readout. -/
theorem adamW_collision (root : K → K) (scale lr wd eps b₁ b₂ : K) (hs : 0 < scale) (hl : 0 < lr)
    (he : 0 < eps) (hw : 0 < 1 - lr * wd) (h₁ : b₁ < 1) (h₂ : b₂ < 1)
    (hz : root 0 = 0) (hc : root ((scale/4)*(scale/4)) = scale/4)
    (link : K → Nat) (hlo : link (-1) = 1) (hmid : link 0 = 2) (hhi : link 1 = 3) :
    let t := displacement scale lr wd eps
    let obs := fun i => readPanel link t (terminal root i first scale lr wd eps b₁ b₂)
    histogram (obs first) = histogram (obs second) ∧
    lost (obs first) = panel.countP fails ∧ lost (obs second) = 0 ∧
    ¬ ∃ predict : List Nat → Nat, ∀ i, predict (histogram (obs i)) = lost (obs i) := by
  dsimp only
  obtain ⟨hfirst, _, hsecond, _⟩ := cold_endpoints root scale lr wd eps b₁ b₂ h₁ h₂ hz hc
  obtain ⟨hflip, hstay⟩ := read_endpoints (displacement_pos hs hl he hw) link hlo hmid hhi
  rw [hfirst, hsecond, hflip, hstay]
  obtain ⟨heq, h2, h0, hf, _⟩ := panel_counts
  refine ⟨heq, h2.trans hf.symm, h0, ?_⟩
  rintro ⟨predict, correct⟩
  have p := correct first
  have q := correct second
  simp only [hfirst, hsecond, hflip, hstay, heq, h2, h0] at p q
  omega

end Field

/-- Any statistic invariant under permutations of the five policy logits gives
the same value to the two endpoints. The reference logits are all zero. -/
theorem logit_statistic_eq {K α : Type} [Zero K] (stat : List K → α)
    (invariant : ∀ xs ys, List.Perm xs ys → stat xs = stat ys) (t : K) :
    stat [0,t,t,0,0] = stat [0,0,0,t,t] := by
  apply invariant
  apply List.Perm.cons
  exact List.perm_append_comm (l₁ := [t,t]) (l₂ := [0,0])

/-- A concrete witness uses exact rationals. Here the two possible corrected
second moments are 0 and 1, on which the identity evaluates the true root. -/
def quarterScore (z : Rat) : Nat := if z < 0 then 1 else if z = 0 then 2 else 3

theorem rational_witness :
    let t := displacement (4 : Rat) 1 0 1
    let obs := fun i => readPanel quarterScore t (terminal id i first 4 1 0 1 (9/10) (999/1000))
    histogram (obs first) = histogram (obs second) ∧
    lost (obs first) = 2 ∧ lost (obs second) = 0 ∧
    ¬ ∃ predict : List Nat → Nat, ∀ i, predict (histogram (obs i)) = lost (obs i) := by
  exact adamW_collision id (4 : Rat) 1 0 1 (9/10) (999/1000)
    (by grind) (by grind) (by grind) (by grind) (by grind) (by grind)
    rfl (by change (4/4 : Rat)*(4/4) = 4/4; grind) quarterScore (by decide) (by decide) (by decide)

end AdamWMonitor
