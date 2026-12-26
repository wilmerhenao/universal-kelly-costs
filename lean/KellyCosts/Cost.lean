import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Topology.Algebra.Order.Field
import Mathlib.Topology.Algebra.Module.Basic

/-!
# The proportional-cost factor `γ` and properties (C1)–(C3) (Proposition 1)

Assets are `Fin d`; `R` is the set of risky assets, on which the cost rate `c ∈ [0, 1)` is charged.
Holdings `h` and targets `b` are portfolios (`InSimplex`: nonnegative, summing to `1`). Trading from
`h` to `b` keeps the fraction `γ(h, b)` of wealth, the root in `[γ_min, 1]` of

  `γ + c Σ_{i ∈ R} |γ b_i - h_i| = 1`,   `γ_min = (1 - c) / (1 + c)`.

The left side (`costEq`) is continuous and increases with slope at least `1 - c`; it is `≥ 1` at
`γ = 1` and `≤ 1` at `γ = γ_min`. So the root exists (intermediate value theorem) and is unique.
`gamma` is defined as that root, and the file proves:

* (C1) `gamma_self`: `γ(h, h) = 1`; `gamma_mem`: `γ_min ≤ γ ≤ 1`; `gamma_corner`: `γ_min` is
  attained by moving all wealth from one risky asset to another;
* (C2) `abs_log_gamma_sub_le`: `ln γ` is Lipschitz in `(h, b)` for the `ℓ¹` distance over risky
  assets, with constant `c / ((1 - c) γ_min) = c (1 + c) / (1 - c)²` (`lipschitz_const_eq`);
* (C3) `gamma_triangle`: `γ(h, b) ≥ γ(h, u) γ(u, b)`;
* `abs_log_gamma_start_le`: changing the holding a trade starts from changes `ln γ` by at most
  `κ = -ln γ_min = ln ((1 + c) / (1 - c))`;
* `gamma_feasible`: in dollars, the trade from `h` to `γ b` satisfies the budget identity of Lemma 2.
-/

open Finset Set

namespace KellyCosts

variable {d : ℕ}

/-- A portfolio: nonnegative weights summing to `1`. -/
def InSimplex (x : Fin d → ℝ) : Prop := (∀ i, 0 ≤ x i) ∧ ∑ i, x i = 1

/-- Smallest possible fraction of wealth kept by one trade. -/
noncomputable def gammaMin (c : ℝ) : ℝ := (1 - c) / (1 + c)

/-- Largest log-loss of one trade, `κ = -ln γ_min`. -/
noncomputable def kappa (c : ℝ) : ℝ := -Real.log (gammaMin c)

/-- Left side of the cost equation, `γ + c Σ_{i ∈ R} |γ b_i - h_i|`. -/
def costEq (c : ℝ) (R : Finset (Fin d)) (h b : Fin d → ℝ) (g : ℝ) : ℝ :=
  g + c * ∑ i ∈ R, |g * b i - h i|

/-- Total value of dollar holdings. -/
def tot (x : Fin d → ℝ) : ℝ := ∑ i, x i

/-- `ℓ¹` norm over the risky assets. -/
def rnorm (R : Finset (Fin d)) (x : Fin d → ℝ) : ℝ := ∑ i ∈ R, |x i|

/-- A trade from dollar holdings `H` to `B` is feasible when value after trading plus costs equals
value before: `tot B + c ‖B - H‖_R = tot H`. -/
def Feasible (c : ℝ) (R : Finset (Fin d)) (H B : Fin d → ℝ) : Prop :=
  tot B + c * rnorm R (B - H) = tot H

section Basic

variable {c : ℝ}

lemma gammaMin_pos (hc0 : 0 ≤ c) (hc1 : c < 1) : 0 < gammaMin c :=
  div_pos (by linarith) (by linarith)

lemma gammaMin_le_one (hc0 : 0 ≤ c) : gammaMin c ≤ 1 := by
  rw [gammaMin, div_le_one (by linarith)]; linarith

lemma gammaMin_mul (hc0 : 0 ≤ c) : gammaMin c * (1 + c) = 1 - c := by
  rw [gammaMin, div_mul_cancel₀ _ (by linarith)]

lemma kappa_eq : kappa c = Real.log ((1 + c) / (1 - c)) := by
  rw [kappa, gammaMin, ← Real.log_inv, inv_div]

lemma kappa_nonneg (hc0 : 0 ≤ c) (hc1 : c < 1) : 0 ≤ kappa c := by
  rw [kappa, neg_nonneg]
  exact Real.log_nonpos (gammaMin_pos hc0 hc1).le (gammaMin_le_one hc0)

lemma sum_le_one_of_inSimplex (R : Finset (Fin d)) {x : Fin d → ℝ} (hx : InSimplex x) :
    ∑ i ∈ R, x i ≤ 1 := by
  rw [← hx.2]
  exact sum_le_sum_of_subset_of_nonneg (subset_univ R) fun i _ _ => hx.1 i

lemma single_inSimplex (i : Fin d) : InSimplex (Pi.single i (1 : ℝ)) := by
  refine ⟨fun k => ?_, by simp⟩
  by_cases hk : k = i
  · subst hk; simp
  · simp [hk]

end Basic

section Root

variable {c : ℝ} (R : Finset (Fin d))

lemma costEq_continuous (h b : Fin d → ℝ) : Continuous (costEq c R h b) := by
  unfold costEq; fun_prop

/-- Slope at least `1 - c`. -/
lemma costEq_slope (hc0 : 0 ≤ c) {h b : Fin d → ℝ} (hb : InSimplex b) {g₁ g₂ : ℝ}
    (h12 : g₁ ≤ g₂) : costEq c R h b g₁ + (1 - c) * (g₂ - g₁) ≤ costEq c R h b g₂ := by
  have hsum : ∑ i ∈ R, |g₁ * b i - h i| ≤ ∑ i ∈ R, |g₂ * b i - h i| + (g₂ - g₁) := by
    have h1 : ∑ i ∈ R, |g₁ * b i - h i| ≤ ∑ i ∈ R, (|g₂ * b i - h i| + (g₂ - g₁) * b i) := by
      apply sum_le_sum
      intro i _
      have := abs_sub_abs_le_abs_sub (g₁ * b i - h i) (g₂ * b i - h i)
      have e : g₁ * b i - h i - (g₂ * b i - h i) = -((g₂ - g₁) * b i) := by ring
      rw [e, abs_neg, abs_of_nonneg (mul_nonneg (by linarith) (hb.1 i))] at this
      linarith
    rw [sum_add_distrib, ← mul_sum] at h1
    have h2 : (g₂ - g₁) * ∑ i ∈ R, b i ≤ g₂ - g₁ :=
      mul_le_of_le_one_right (by linarith) (sum_le_one_of_inSimplex R hb)
    linarith
  have := mul_le_mul_of_nonneg_left hsum hc0
  unfold costEq
  nlinarith

lemma one_le_costEq_one (hc0 : 0 ≤ c) (h b : Fin d → ℝ) : 1 ≤ costEq c R h b 1 :=
  le_add_of_nonneg_right (mul_nonneg hc0 (sum_nonneg fun _ _ => abs_nonneg _))

lemma costEq_gammaMin_le (hc0 : 0 ≤ c) (hc1 : c < 1) {h b : Fin d → ℝ} (hh : InSimplex h)
    (hb : InSimplex b) : costEq c R h b (gammaMin c) ≤ 1 := by
  set γ := gammaMin c
  have hγ : 0 ≤ γ := (gammaMin_pos hc0 hc1).le
  have hterm : ∀ i ∈ R, |γ * b i - h i| ≤ γ * b i + h i := fun i _ => by
    have := hb.1 i; have := hh.1 i
    rw [abs_le]; constructor <;> nlinarith
  have hS := sum_le_sum hterm
  rw [sum_add_distrib, ← mul_sum] at hS
  have hb1 := sum_le_one_of_inSimplex R hb
  have hh1 := sum_le_one_of_inSimplex R hh
  have : γ * ∑ i ∈ R, b i ≤ γ := mul_le_of_le_one_right hγ hb1
  have hS' : ∑ i ∈ R, |γ * b i - h i| ≤ γ + 1 := by linarith
  have := mul_le_mul_of_nonneg_left hS' hc0
  have := gammaMin_mul hc0
  unfold costEq
  nlinarith

lemma exists_root (hc0 : 0 ≤ c) (hc1 : c < 1) {h b : Fin d → ℝ} (hh : InSimplex h) (hb : InSimplex b) :
    ∃ g ∈ Icc (gammaMin c) 1, costEq c R h b g = 1 :=
  intermediate_value_Icc (gammaMin_le_one hc0) (costEq_continuous R h b).continuousOn
    ⟨costEq_gammaMin_le R hc0 hc1 hh hb, one_le_costEq_one R hc0 h b⟩

end Root

/-- The fraction of wealth kept by trading from `h` to `b`: the root of `costEq` in `[γ_min, 1]`
(Hilbert's choice; `gamma_spec` shows it is a root whenever `h` and `b` are portfolios). -/
noncomputable def gamma (c : ℝ) (R : Finset (Fin d)) (h b : Fin d → ℝ) : ℝ :=
  Classical.epsilon fun g => g ∈ Icc (gammaMin c) 1 ∧ costEq c R h b g = 1

section Gamma

variable {c : ℝ} (R : Finset (Fin d)) {h b : Fin d → ℝ}

lemma gamma_spec (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) (hb : InSimplex b) :
    gamma c R h b ∈ Icc (gammaMin c) 1 ∧ costEq c R h b (gamma c R h b) = 1 := by
  obtain ⟨g, hg, hg1⟩ := exists_root R hc0 hc1 hh hb
  exact Classical.epsilon_spec (p := fun g => g ∈ Icc (gammaMin c) 1 ∧ costEq c R h b g = 1)
    ⟨g, hg, hg1⟩

/-- (C1) `γ_min ≤ γ ≤ 1`. -/
lemma gamma_mem (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) (hb : InSimplex b) :
    gamma c R h b ∈ Icc (gammaMin c) 1 :=
  (gamma_spec R hc0 hc1 hh hb).1

lemma gamma_pos (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) (hb : InSimplex b) :
    0 < gamma c R h b :=
  (gammaMin_pos hc0 hc1).trans_le (gamma_mem R hc0 hc1 hh hb).1

/-- Any `g` with `costEq g ≤ 1` is at most `γ`. -/
lemma le_gamma_of (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) (hb : InSimplex b) {g : ℝ}
    (hg : costEq c R h b g ≤ 1) : g ≤ gamma c R h b := by
  refine le_of_not_gt fun hlt => ?_
  have := costEq_slope R hc0 hb hlt.le (h := h)
  rw [(gamma_spec R hc0 hc1 hh hb).2] at this
  have : 0 < (1 - c) * (g - gamma c R h b) := mul_pos (by linarith) (by linarith)
  linarith

/-- Any `g` with `costEq g ≥ 1` is at least `γ`. -/
lemma gamma_le_of (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) (hb : InSimplex b) {g : ℝ}
    (hg : 1 ≤ costEq c R h b g) : gamma c R h b ≤ g := by
  refine le_of_not_gt fun hlt => ?_
  have := costEq_slope R hc0 hb hlt.le (h := h)
  rw [(gamma_spec R hc0 hc1 hh hb).2] at this
  have : 0 < (1 - c) * (gamma c R h b - g) := mul_pos (by linarith) (by linarith)
  linarith

/-- The root is unique. -/
lemma eq_gamma_of (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) (hb : InSimplex b) {g : ℝ}
    (hg : costEq c R h b g = 1) : g = gamma c R h b :=
  le_antisymm (le_gamma_of R hc0 hc1 hh hb hg.le) (gamma_le_of R hc0 hc1 hh hb hg.ge)

/-- (C1) No trade, no cost: `γ(h, h) = 1`. -/
theorem gamma_self (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) : gamma c R h h = 1 :=
  (eq_gamma_of R hc0 hc1 hh hh (by simp [costEq])).symm

/-- (C1) `γ_min` is attained: moving all wealth from one risky asset to another. -/
theorem gamma_corner (hc0 : 0 ≤ c) (hc1 : c < 1) {i j : Fin d} (hi : i ∈ R) (hj : j ∈ R)
    (hij : i ≠ j) : gamma c R (Pi.single i 1) (Pi.single j 1) = gammaMin c := by
  symm
  apply eq_gamma_of R hc0 hc1 (single_inSimplex i) (single_inSimplex j)
  have hpos := gammaMin_pos hc0 hc1
  have hterm : ∀ k, |gammaMin c * (Pi.single j (1 : ℝ) : Fin d → ℝ) k
      - (Pi.single i (1 : ℝ) : Fin d → ℝ) k|
      = (if k = j then gammaMin c else 0) + (if k = i then 1 else 0) := by
    intro k
    by_cases hkj : k = j
    · subst hkj
      simp [Ne.symm hij, abs_of_pos hpos]
    · by_cases hki : k = i
      · subst hki; simp [hkj]
      · simp [hkj, hki]
  unfold costEq
  rw [sum_congr rfl fun k _ => hterm k, sum_add_distrib, sum_ite_eq', sum_ite_eq']
  simp only [hj, hi, ↓reduceIte]
  have := gammaMin_mul hc0
  linarith

/-- A full buy: from all cash (an asset `i ∉ R`, not charged) to all in a risky asset `j ∈ R`
keeps `1 / (1 + c)` of wealth. -/
theorem gamma_buy (hc0 : 0 ≤ c) (hc1 : c < 1) {i j : Fin d} (hi : i ∉ R) (hj : j ∈ R) :
    gamma c R (Pi.single i 1) (Pi.single j 1) = 1 / (1 + c) := by
  symm
  apply eq_gamma_of R hc0 hc1 (single_inSimplex i) (single_inSimplex j)
  have hpos : 0 < 1 / (1 + c) := by positivity
  have hterm : ∀ k ∈ R, |1 / (1 + c) * (Pi.single j (1 : ℝ) : Fin d → ℝ) k
      - (Pi.single i (1 : ℝ) : Fin d → ℝ) k| = if k = j then 1 / (1 + c) else 0 := by
    intro k hk
    have hki : k ≠ i := fun h => hi (h ▸ hk)
    by_cases hkj : k = j
    · subst hkj; simp [hki]; linarith
    · simp [hki, hkj]
  unfold costEq
  rw [sum_congr rfl hterm, sum_ite_eq']
  simp only [hj, ↓reduceIte]
  field_simp

/-- A full sale: from all in a risky asset `j ∈ R` to all cash (`i ∉ R`) keeps `1 - c`. -/
theorem gamma_sell (hc0 : 0 ≤ c) (hc1 : c < 1) {i j : Fin d} (hi : i ∉ R) (hj : j ∈ R) :
    gamma c R (Pi.single j 1) (Pi.single i 1) = 1 - c := by
  symm
  apply eq_gamma_of R hc0 hc1 (single_inSimplex j) (single_inSimplex i)
  have hterm : ∀ k ∈ R, |(1 - c) * (Pi.single i (1 : ℝ) : Fin d → ℝ) k
      - (Pi.single j (1 : ℝ) : Fin d → ℝ) k| = if k = j then 1 else 0 := by
    intro k hk
    have hki : k ≠ i := fun h => hi (h ▸ hk)
    by_cases hkj : k = j
    · subst hkj; simp [hki]
    · simp [hki, hkj]
  unfold costEq
  rw [sum_congr rfl hterm, sum_ite_eq']
  simp only [hj, ↓reduceIte]
  ring

/-- Round trip: a buy followed by a sale loses exactly `κ`:
`ln (1 / (1 + c)) + ln (1 - c) = -κ`. -/
theorem log_buy_add_log_sell (hc0 : 0 ≤ c) (hc1 : c < 1) :
    Real.log (1 / (1 + c)) + Real.log (1 - c) = -kappa c := by
  rw [kappa_eq, ← Real.log_mul (by positivity) (by linarith), ← Real.log_inv, inv_div]
  congr 1
  field_simp

/-- (C3) Triangle inequality: `γ(h, b) ≥ γ(h, u) γ(u, b)`. -/
theorem gamma_triangle (hc0 : 0 ≤ c) (hc1 : c < 1) {u : Fin d → ℝ} (hh : InSimplex h)
    (hu : InSimplex u) (hb : InSimplex b) :
    gamma c R h u * gamma c R u b ≤ gamma c R h b := by
  apply le_gamma_of R hc0 hc1 hh hb
  set g₁ := gamma c R h u
  set g₂ := gamma c R u b
  have hg₁ : 0 ≤ g₁ := (gamma_pos R hc0 hc1 hh hu).le
  have e₁ := (gamma_spec R hc0 hc1 hh hu).2
  have e₂ := (gamma_spec R hc0 hc1 hu hb).2
  unfold costEq at e₁ e₂ ⊢
  have hterm : ∀ i ∈ R, |g₁ * g₂ * b i - h i| ≤ g₁ * |g₂ * b i - u i| + |g₁ * u i - h i| :=
    fun i _ => by
      have e : g₁ * g₂ * b i - h i = g₁ * (g₂ * b i - u i) + (g₁ * u i - h i) := by ring
      rw [e]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_of_nonneg hg₁]
  have hS := sum_le_sum hterm
  rw [sum_add_distrib, ← mul_sum] at hS
  have := mul_le_mul_of_nonneg_left hS hc0
  have e₂' : c * ∑ i ∈ R, |g₂ * b i - u i| = 1 - g₂ := by linarith
  calc g₁ * g₂ + c * ∑ i ∈ R, |g₁ * g₂ * b i - h i|
      ≤ g₁ * g₂ + (g₁ * (c * ∑ i ∈ R, |g₂ * b i - u i|) + c * ∑ i ∈ R, |g₁ * u i - h i|) := by
        nlinarith
    _ = 1 := by rw [e₂']; linarith

/-- Starting a trade from `h` instead of `u` costs at most a factor `γ_min`. -/
theorem gamma_start_change (hc0 : 0 ≤ c) (hc1 : c < 1) {u : Fin d → ℝ} (hh : InSimplex h)
    (hu : InSimplex u) (hb : InSimplex b) : gammaMin c * gamma c R u b ≤ gamma c R h b :=
  (mul_le_mul_of_nonneg_right (gamma_mem R hc0 hc1 hh hu).1 (gamma_pos R hc0 hc1 hu hb).le).trans
    (gamma_triangle R hc0 hc1 hh hu hb)

/-- Changing the starting holding changes the log of the first trade's factor by at most `κ`
(Proposition 1). -/
theorem abs_log_gamma_start_le (hc0 : 0 ≤ c) (hc1 : c < 1) {u : Fin d → ℝ} (hh : InSimplex h)
    (hu : InSimplex u) (hb : InSimplex b) :
    |Real.log (gamma c R h b) - Real.log (gamma c R u b)| ≤ kappa c := by
  have hm := gammaMin_pos hc0 hc1
  have p1 := gamma_pos R hc0 hc1 hh hb
  have p2 := gamma_pos R hc0 hc1 hu hb
  have l1 := Real.log_le_log (mul_pos hm p2) (gamma_start_change R hc0 hc1 hh hu hb)
  have l2 := Real.log_le_log (mul_pos hm p1) (gamma_start_change R hc0 hc1 hu hh hb)
  rw [Real.log_mul hm.ne' p2.ne'] at l1
  rw [Real.log_mul hm.ne' p1.ne'] at l2
  rw [abs_le, kappa]
  constructor <;> linarith

/-- In dollars, the trade from `h` to `γ(h, b) b` satisfies the budget identity of Lemma 2. -/
theorem gamma_feasible (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) (hb : InSimplex b) :
    Feasible c R h (gamma c R h b • b) := by
  have e := (gamma_spec R hc0 hc1 hh hb).2
  unfold Feasible tot rnorm
  unfold costEq at e
  simp only [Pi.smul_apply, smul_eq_mul, Pi.sub_apply]
  rw [← mul_sum, hb.2, hh.2, mul_one]
  exact e

/-! ### (C2) Lipschitz continuity of `ln γ` -/

/-- Moving `(h, b)` moves `costEq` at any `g ∈ [0, 1]` by at most `c` times the `ℓ¹` distance. -/
lemma costEq_perturb {h' b' : Fin d → ℝ} {g : ℝ} (hc0 : 0 ≤ c) (hg0 : 0 ≤ g) (hg1 : g ≤ 1) :
    costEq c R h b g ≤
      costEq c R h' b' g + c * (∑ i ∈ R, |h i - h' i| + ∑ i ∈ R, |b i - b' i|) := by
  have hterm : ∀ i ∈ R, |g * b i - h i| ≤ |g * b' i - h' i| + (|h i - h' i| + |b i - b' i|) :=
    fun i _ => by
      have h1 := abs_sub_abs_le_abs_sub (g * b i - h i) (g * b' i - h' i)
      have e : g * b i - h i - (g * b' i - h' i) = g * (b i - b' i) + (h' i - h i) := by ring
      rw [e] at h1
      have h2 := abs_add_le (g * (b i - b' i)) (h' i - h i)
      rw [abs_mul, abs_of_nonneg hg0, abs_sub_comm (h' i)] at h2
      have h3 : g * |b i - b' i| ≤ |b i - b' i| := mul_le_of_le_one_left (abs_nonneg _) hg1
      linarith
  have hS := sum_le_sum hterm
  rw [sum_add_distrib, sum_add_distrib] at hS
  have := mul_le_mul_of_nonneg_left hS hc0
  unfold costEq
  rw [← sum_add_distrib]
  rw [sum_add_distrib]
  nlinarith

lemma gamma_sub_le (hc0 : 0 ≤ c) (hc1 : c < 1) {h' b' : Fin d → ℝ} (hh : InSimplex h)
    (hb : InSimplex b) (hh' : InSimplex h') (hb' : InSimplex b') :
    gamma c R h b - gamma c R h' b' ≤
      c * (∑ i ∈ R, |h i - h' i| + ∑ i ∈ R, |b i - b' i|) / (1 - c) := by
  set D := ∑ i ∈ R, |h i - h' i| + ∑ i ∈ R, |b i - b' i|
  have hD : 0 ≤ D := add_nonneg (sum_nonneg fun _ _ => abs_nonneg _)
    (sum_nonneg fun _ _ => abs_nonneg _)
  have hc' : 0 < 1 - c := by linarith
  set g := gamma c R h b
  set g' := gamma c R h' b'
  rcases le_or_gt g g' with hle | hlt
  · have : 0 ≤ c * D / (1 - c) := div_nonneg (mul_nonneg hc0 hD) hc'.le
    linarith
  have hslope := costEq_slope R hc0 hb hlt.le (h := h)
  rw [(gamma_spec R hc0 hc1 hh hb).2] at hslope
  have hmem' := gamma_mem R hc0 hc1 hh' hb'
  have hpert := costEq_perturb R (h := h') (b := b') (h' := h) (b' := b) hc0
    ((gammaMin_pos hc0 hc1).le.trans hmem'.1) hmem'.2
  rw [(gamma_spec R hc0 hc1 hh' hb').2] at hpert
  have hDsym : ∑ i ∈ R, |h' i - h i| + ∑ i ∈ R, |b' i - b i| = D := by
    simp only [D, abs_sub_comm (h' _), abs_sub_comm (b' _)]
  rw [hDsym] at hpert
  rw [le_div_iff₀ hc']
  nlinarith

/-- (C2) `ln γ` is Lipschitz in `(h, b)` for the `ℓ¹` distance over risky assets, with constant
`c / ((1 - c) γ_min)`. -/
theorem abs_log_gamma_sub_le (hc0 : 0 ≤ c) (hc1 : c < 1) {h' b' : Fin d → ℝ} (hh : InSimplex h)
    (hb : InSimplex b) (hh' : InSimplex h') (hb' : InSimplex b') :
    |Real.log (gamma c R h b) - Real.log (gamma c R h' b')| ≤
      c / ((1 - c) * gammaMin c) * (∑ i ∈ R, |h i - h' i| + ∑ i ∈ R, |b i - b' i|) := by
  set D := ∑ i ∈ R, |h i - h' i| + ∑ i ∈ R, |b i - b' i|
  have hD : 0 ≤ D := add_nonneg (sum_nonneg fun _ _ => abs_nonneg _)
    (sum_nonneg fun _ _ => abs_nonneg _)
  have hc' : 0 < 1 - c := by linarith
  have hm := gammaMin_pos hc0 hc1
  -- one direction, for any two pairs, from `gamma_sub_le` and `ln x ≤ x - 1`
  have key : ∀ {h₁ b₁ h₂ b₂ : Fin d → ℝ}, InSimplex h₁ → InSimplex b₁ → InSimplex h₂ →
      InSimplex b₂ → ∑ i ∈ R, |h₁ i - h₂ i| + ∑ i ∈ R, |b₁ i - b₂ i| = D →
      Real.log (gamma c R h₁ b₁) - Real.log (gamma c R h₂ b₂) ≤
        c / ((1 - c) * gammaMin c) * D := by
    intro h₁ b₁ h₂ b₂ s1 s2 s3 s4 hD'
    have p1 := gamma_pos R hc0 hc1 s1 s2
    have p2 := gamma_pos R hc0 hc1 s3 s4
    have hsub := gamma_sub_le R hc0 hc1 s1 s2 s3 s4
    rw [hD'] at hsub
    have hmin := (gamma_mem R hc0 hc1 s3 s4).1
    rw [← Real.log_div p1.ne' p2.ne']
    refine (Real.log_le_sub_one_of_pos (div_pos p1 p2)).trans ?_
    rw [div_sub_one p2.ne']
    have hK : 0 ≤ c / ((1 - c) * gammaMin c) * D :=
      mul_nonneg (div_nonneg hc0 (mul_pos hc' hm).le) hD
    rcases le_or_gt (gamma c R h₁ b₁ - gamma c R h₂ b₂) 0 with hn | hp
    · exact (div_nonpos_of_nonpos_of_nonneg hn p2.le).trans hK
    · calc (gamma c R h₁ b₁ - gamma c R h₂ b₂) / gamma c R h₂ b₂
          ≤ (gamma c R h₁ b₁ - gamma c R h₂ b₂) / gammaMin c :=
            div_le_div_of_nonneg_left hp.le hm hmin
        _ ≤ (c * D / (1 - c)) / gammaMin c := by gcongr
        _ = c / ((1 - c) * gammaMin c) * D := by field_simp
  rw [abs_le]
  constructor
  · have := key hh' hb' hh hb (by simp only [D, abs_sub_comm (h' _), abs_sub_comm (b' _)])
    linarith
  · exact key hh hb hh' hb' rfl

/-- The constant of (C2) equals `c (1 + c) / (1 - c)²`. -/
theorem lipschitz_const_eq (hc0 : 0 ≤ c) (hc1 : c < 1) :
    c / ((1 - c) * gammaMin c) = c * (1 + c) / (1 - c) ^ 2 := by
  have : (1 - c) ≠ 0 := by linarith
  have : (1 + c) ≠ 0 := by linarith
  rw [gammaMin]
  field_simp

end Gamma

/-! ### Costs on every asset: `R = univ` -/

section AllAssets

variable {c : ℝ} {h b : Fin d → ℝ}

/-- slope at least `1 - c`. -/
theorem cost_monotone (hc0 : 0 ≤ c) (hb : InSimplex b) {γ' γ : ℝ} (hγ : γ' ≤ γ) :
    (1 - c) * (γ - γ') ≤ costEq c univ h b γ - costEq c univ h b γ' := by
  have := costEq_slope univ hc0 hb hγ (h := h)
  linarith

/-- the bracket `F(γ_min) ≤ 1 ≤ F(1)`. -/
theorem cost_bracket (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) (hb : InSimplex b) :
    costEq c univ h b ((1 - c) / (1 + c)) ≤ 1 ∧ 1 ≤ costEq c univ h b 1 :=
  ⟨costEq_gammaMin_le univ hc0 hc1 hh hb, one_le_costEq_one univ hc0 h b⟩

/-- the root in `[γ_min, 1]` exists and is unique. -/
theorem cost_existsUnique_root (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h)
    (hb : InSimplex b) :
    ∃! γ, γ ∈ Icc ((1 - c) / (1 + c)) 1 ∧ costEq c univ h b γ = 1 :=
  ⟨gamma c univ h b, gamma_spec univ hc0 hc1 hh hb,
    fun _ hy => eq_gamma_of univ hc0 hc1 hh hb hy.2⟩

end AllAssets

end KellyCosts
