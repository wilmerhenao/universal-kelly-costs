import KellyCosts.Cost
import Mathlib.Order.Filter.AtTopBot.Basic
import Mathlib.Topology.Algebra.Order.Field

/-!
# How `γ` depends on the cost rate

For `0 ≤ c' ≤ c < 1` and portfolios `h b`:

* `gamma_mul_le`: for every `s` with `|s i| ≤ 1` on `R`,
  `γ_c (1 + c ⟨s,b⟩_R) ≤ 1 + c ⟨s,h⟩_R`; `exists_sign_gamma_eq`: equality for the sign pattern of
  `γ_c b - h` (so `γ_c = min_s (1 + c⟨s,h⟩)/(1 + c⟨s,b⟩)`, the formula in the proof of Lemma 5);
* `gamma_antitone_rate`: `γ_c ≤ γ_{c'}`;
* `abs_log_gamma_rate_sub_le_kappa`: `|ln γ_c - ln γ_{c'}| ≤ |κ c - κ c'|`;
* `abs_lim_sub_le`: the last line of the proof of Lemma 5, passing a per-step bound `n δ` on
  the difference of two sequences to their growth rates.

-/

open Finset Set

namespace KellyCosts

variable {d : ℕ} (R : Finset (Fin d)) {h b : Fin d → ℝ} {c c' : ℝ}

/-- `⟨s, x⟩_R = Σ_{i ∈ R} s_i x_i`. -/
def sdot (s x : Fin d → ℝ) : ℝ := ∑ i ∈ R, s i * x i

lemma abs_sdot_le_one {s x : Fin d → ℝ} (hs : ∀ i ∈ R, |s i| ≤ 1) (hx : InSimplex x) :
    |sdot R s x| ≤ 1 := by
  unfold sdot
  calc |∑ i ∈ R, s i * x i| ≤ ∑ i ∈ R, |s i * x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ R, x i := sum_le_sum fun i hi => by
        rw [abs_mul, abs_of_nonneg (hx.1 i)]
        exact mul_le_of_le_one_left (hx.1 i) (hs i hi)
    _ ≤ 1 := sum_le_one_of_inSimplex R hx

lemma abs_sdot_sub_le_rnorm {s : Fin d → ℝ} (hs : ∀ i ∈ R, |s i| ≤ 1) :
    |sdot R s h - sdot R s b| ≤ rnorm R (h - b) := by
  unfold sdot rnorm
  rw [← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_)
  rw [← mul_sub, abs_mul, Pi.sub_apply]
  exact mul_le_of_le_one_left (abs_nonneg _) (hs i hi)

/-- Every `s` with `|s_i| ≤ 1` on `R` bounds `γ`: `γ (1 + c⟨s,b⟩) ≤ 1 + c⟨s,h⟩`. -/
theorem gamma_mul_le (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) (hb : InSimplex b)
    {s : Fin d → ℝ} (hs : ∀ i ∈ R, |s i| ≤ 1) :
    gamma c R h b * (1 + c * sdot R s b) ≤ 1 + c * sdot R s h := by
  have h1 := (gamma_spec R hc0 hc1 hh hb).2
  unfold costEq at h1
  set g := gamma c R h b
  have key : ∑ i ∈ R, s i * (g * b i - h i) ≤ ∑ i ∈ R, |g * b i - h i| :=
    sum_le_sum fun i hi =>
      (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_of_le_one_left (abs_nonneg _) (hs i hi))
  have expand : ∑ i ∈ R, s i * (g * b i - h i) = g * sdot R s b - sdot R s h := by
    unfold sdot; rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
  nlinarith [mul_le_mul_of_nonneg_left key hc0]

/-- The sign pattern of `γ b - h` attains the bound. -/
theorem exists_sign_gamma_eq (hc0 : 0 ≤ c) (hc1 : c < 1) (hh : InSimplex h) (hb : InSimplex b) :
    ∃ s : Fin d → ℝ, (∀ i ∈ R, |s i| ≤ 1) ∧
      gamma c R h b * (1 + c * sdot R s b) = 1 + c * sdot R s h := by
  have h1 := (gamma_spec R hc0 hc1 hh hb).2
  unfold costEq at h1
  set g := gamma c R h b
  refine ⟨fun i => if 0 ≤ g * b i - h i then 1 else -1, fun i _ => by dsimp only; split_ifs <;> simp, ?_⟩
  have hterm : ∀ i ∈ R, (if 0 ≤ g * b i - h i then (1 : ℝ) else -1) * (g * b i - h i)
      = |g * b i - h i| := by
    intro i _
    split_ifs with hp
    · rw [one_mul, abs_of_nonneg hp]
    · rw [abs_of_neg (not_le.1 hp)]; ring
  have expand : ∑ i ∈ R, (if 0 ≤ g * b i - h i then (1 : ℝ) else -1) * (g * b i - h i)
      = g * sdot R (fun i => if 0 ≤ g * b i - h i then 1 else -1) b
        - sdot R (fun i => if 0 ≤ g * b i - h i then 1 else -1) h := by
    unfold sdot; rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
  rw [sum_congr rfl hterm] at expand
  linear_combination h1 - c * expand

/-- `γ` is nonincreasing in the cost rate. -/
theorem gamma_antitone_rate (hc'0 : 0 ≤ c') (hcc : c' ≤ c) (hc1 : c < 1)
    (hh : InSimplex h) (hb : InSimplex b) : gamma c R h b ≤ gamma c' R h b := by
  have hc'1 : c' < 1 := hcc.trans_lt hc1
  have hc0 : 0 ≤ c := hc'0.trans hcc
  apply gamma_le_of R hc0 hc1 hh hb
  have h1 := (gamma_spec R hc'0 hc'1 hh hb).2
  unfold costEq at h1 ⊢
  have hs : 0 ≤ ∑ i ∈ R, |gamma c' R h b * b i - h i| := sum_nonneg fun _ _ => abs_nonneg _
  nlinarith [mul_le_mul_of_nonneg_right hcc hs]

/-- The two algebraic inequalities behind the `κ` bound (`x, y ∈ [-1, 1]`, `0 ≤ c' ≤ c < 1`):
`(1 + c'x)(1 + cy)(1 - c)(1 + c') ≤ (1 + cx)(1 + c'y)(1 + c)(1 - c')`. -/
lemma ratio_le_kappa_ratio {x y : ℝ} (hx : |x| ≤ 1) (hy : |y| ≤ 1) (hc'0 : 0 ≤ c') (hcc : c' ≤ c)
    (hc1 : c < 1) :
    (1 + c' * x) * (1 + c * y) * ((1 - c) * (1 + c'))
      ≤ (1 + c * x) * (1 + c' * y) * ((1 + c) * (1 - c')) := by
  obtain ⟨hx1, hx2⟩ := abs_le.1 hx
  obtain ⟨hy1, hy2⟩ := abs_le.1 hy
  -- (1+c'x)(1-c) ≤ (1-c')(1+cx): difference (c-c')(1+x) ≥ 0
  have hA : (1 + c' * x) * (1 - c) ≤ (1 - c') * (1 + c * x) := by nlinarith
  -- (1+cy)(1+c') ≤ (1+c)(1+c'y): difference (c-c')(1-y) ≥ 0
  have hB : (1 + c * y) * (1 + c') ≤ (1 + c) * (1 + c' * y) := by nlinarith
  have q1 : 0 ≤ 1 + c' * x := by nlinarith
  have q2 : 0 ≤ 1 + c * y := by nlinarith
  have q3 : 0 ≤ 1 + c * x := by nlinarith
  have p2 : 0 ≤ (1 + c * y) * (1 + c') := mul_nonneg q2 (by linarith)
  have p3 : 0 ≤ (1 - c') * (1 + c * x) := mul_nonneg (by linarith) q3
  calc (1 + c' * x) * (1 + c * y) * ((1 - c) * (1 + c'))
        = ((1 + c' * x) * (1 - c)) * ((1 + c * y) * (1 + c')) := by ring
    _ ≤ ((1 - c') * (1 + c * x)) * ((1 + c) * (1 + c' * y)) := mul_le_mul hA hB p2 p3
    _ = (1 + c * x) * (1 + c' * y) * ((1 + c) * (1 - c')) := by ring

/-- One side of the `κ` bound, for `c' ≤ c`: `ln γ_{c'} - ln γ_c ≤ κ c - κ c'`. -/
lemma log_gamma_rate_sub_le_kappa_aux (hc'0 : 0 ≤ c') (hcc : c' ≤ c) (hc1 : c < 1)
    (hh : InSimplex h) (hb : InSimplex b) :
    Real.log (gamma c' R h b) - Real.log (gamma c R h b) ≤ kappa c - kappa c' := by
  have hc0 : 0 ≤ c := hc'0.trans hcc
  have hc'1 : c' < 1 := hcc.trans_lt hc1
  obtain ⟨s, hs, heq⟩ := exists_sign_gamma_eq R hc0 hc1 hh hb
  have hle := gamma_mul_le R hc'0 hc'1 hh hb hs
  have hx := abs_sdot_le_one R hs hh
  have hy := abs_sdot_le_one R hs hb
  have hkey := ratio_le_kappa_ratio hx hy hc'0 hcc hc1
  set x := sdot R s h
  set y := sdot R s b
  set g := gamma c R h b
  set g' := gamma c' R h b
  have hg := gamma_pos R hc0 hc1 hh hb
  have hg' := gamma_pos R hc'0 hc'1 hh hb
  obtain ⟨hy1, hy2⟩ := abs_le.1 hy
  have hA : 0 < 1 + c' * y := by nlinarith
  have hB : 0 < 1 + c * y := by nlinarith
  have hpos : 0 < (1 - c) * (1 + c') := by nlinarith
  -- `γ_{c'} (1-c)(1+c') ≤ γ_c (1+c)(1-c')`
  have hmain : g' * ((1 - c) * (1 + c')) ≤ g * ((1 + c) * (1 - c')) := by
    have e1 : g' * ((1 - c) * (1 + c')) * ((1 + c' * y) * (1 + c * y))
        ≤ (1 + c' * x) * (1 + c * y) * ((1 - c) * (1 + c')) := by
      have := mul_le_mul_of_nonneg_right hle (mul_nonneg hB.le hpos.le)
      nlinarith
    have e2 : (1 + c * x) * (1 + c' * y) * ((1 + c) * (1 - c'))
        = g * ((1 + c) * (1 - c')) * ((1 + c' * y) * (1 + c * y)) := by
      rw [← heq]; ring
    exact le_of_mul_le_mul_right (e1.trans (hkey.trans e2.le)) (mul_pos hA hB)
  have hl := Real.log_le_log (mul_pos hg' hpos) hmain
  rw [Real.log_mul hg'.ne' hpos.ne', Real.log_mul hg.ne' (by nlinarith),
    Real.log_mul (by linarith) (by linarith), Real.log_mul (by linarith) (by linarith)] at hl
  rw [kappa_eq, kappa_eq, Real.log_div (by linarith) (by linarith),
    Real.log_div (by linarith) (by linarith)]
  linarith

/-- **Per-trade step of Lemma 5.** `|ln γ_c - ln γ_{c'}| ≤ |κ c - κ c'|`. -/
theorem abs_log_gamma_rate_sub_le_kappa (hc0 : 0 ≤ c) (hc1 : c < 1) (hc'0 : 0 ≤ c')
    (hc'1 : c' < 1) (hh : InSimplex h) (hb : InSimplex b) :
    |Real.log (gamma c R h b) - Real.log (gamma c' R h b)| ≤ |kappa c - kappa c'| := by
  rcases le_total c' c with hcc | hcc
  · have h1 := log_gamma_rate_sub_le_kappa_aux R hc'0 hcc hc1 hh hb
    have h2 := Real.log_le_log (gamma_pos R hc0 hc1 hh hb)
      (gamma_antitone_rate R hc'0 hcc hc1 hh hb)
    rw [abs_of_nonpos (by linarith), abs_of_nonneg (by linarith)]
    linarith
  · have h1 := log_gamma_rate_sub_le_kappa_aux R hc0 hcc hc'1 hh hb
    have h2 := Real.log_le_log (gamma_pos R hc'0 hc'1 hh hb)
      (gamma_antitone_rate R hc0 hcc hc'1 hh hb)
    rw [abs_of_nonneg (by linarith), abs_of_nonpos (by linarith)]
    linarith

/-- The last line of the proof of Lemma 5: if `a n / n → W`, `a' n / n → W'` and
`|a n - a' n| ≤ n δ` for `n ≥ 1`, then `|W - W'| ≤ δ`. -/
theorem abs_lim_sub_le {a a' : ℕ → ℝ} {W W' δ : ℝ}
    (ha : Filter.Tendsto (fun n => a n / n) Filter.atTop (nhds W))
    (ha' : Filter.Tendsto (fun n => a' n / n) Filter.atTop (nhds W'))
    (hd : ∀ n, 1 ≤ n → |a n - a' n| ≤ n * δ) : |W - W'| ≤ δ := by
  have ht : Filter.Tendsto (fun n => |a n / n - a' n / n|) Filter.atTop (nhds |W - W'|) :=
    (ha.sub ha').abs
  refine le_of_tendsto ht ?_
  filter_upwards [Filter.eventually_ge_atTop 1] with n hn
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  rw [← sub_div, abs_div, abs_of_pos hn0, div_le_iff₀ hn0, mul_comm]
  exact hd n hn

end KellyCosts
