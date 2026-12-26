import Mathlib.Analysis.Subadditive

/-!
# Fekete's lemma with a constant (Lemma 4, deterministic part)

If a real sequence is additive up to a constant `κ`,
`|a (m + l) - a m - a l| ≤ κ` for all `m, l ≥ 1`, then `a n / n` converges to some `W`, and
`n W - κ ≤ a n ≤ n W + κ` for every `n ≥ 1`.

In the paper, `a m = E V_m` and `W = W_c`. The probabilistic part of Lemma 4 (the quasi-additivity
of `E V_m`, from block pasting and (C3)) is not formalized; this file checks the step from
quasi-additivity to the limit and its explicit error bound.

The proof applies Mathlib's Fekete lemma (`Subadditive.tendsto_lim`) to `a n + κ`, which is
subadditive, and to `-a n + κ`.
-/

open Filter Topology Set

namespace KellyCosts

/-- Additivity up to the constant `κ`, for indices `≥ 1`. -/
def QuasiAdditive (a : ℕ → ℝ) (κ : ℝ) : Prop :=
  ∀ m l : ℕ, 1 ≤ m → 1 ≤ l → |a (m + l) - a m - a l| ≤ κ

lemma QuasiAdditive.nonneg {a : ℕ → ℝ} {κ : ℝ} (h : QuasiAdditive a κ) : 0 ≤ κ :=
  (abs_nonneg _).trans (h 1 1 le_rfl le_rfl)

lemma QuasiAdditive.neg {a : ℕ → ℝ} {κ : ℝ} (h : QuasiAdditive a κ) :
    QuasiAdditive (fun n => -a n) κ := by
  intro m l hm hl
  have := h m l hm hl
  rw [show -a (m + l) - -a m - -a l = -(a (m + l) - a m - a l) by ring, abs_neg]
  exact this

/-- Superadditive lower bound: `a n - κ ≥ n (a 1 - κ)`. -/
lemma QuasiAdditive.lower {a : ℕ → ℝ} {κ : ℝ} (h : QuasiAdditive a κ) :
    ∀ n : ℕ, 1 ≤ n → (n : ℝ) * (a 1 - κ) ≤ a n - κ := by
  intro n hn
  induction n, hn using Nat.le_induction with
  | base => simp
  | succ n hn ih =>
    have h1 := (abs_le.mp (h n 1 hn le_rfl)).1
    push_cast
    linarith

/-- One side of the lemma: `(a n + κ) / n` converges to its infimum `L`, so `n L ≤ a n + κ`. -/
lemma QuasiAdditive.exists_lim_le {a : ℕ → ℝ} {κ : ℝ} (h : QuasiAdditive a κ) :
    ∃ L : ℝ, Tendsto (fun n : ℕ => a n / n) atTop (𝓝 L) ∧
      ∀ n : ℕ, 1 ≤ n → (n : ℝ) * L ≤ a n + κ := by
  have hκ := h.nonneg
  set v : ℕ → ℝ := fun n => if n = 0 then 0 else a n + κ with hv
  have hsub : Subadditive v := by
    intro m l
    rcases Nat.eq_zero_or_pos m with rfl | hm
    · simp [hv]
    rcases Nat.eq_zero_or_pos l with rfl | hl
    · simp [hv]
    have hml : m + l ≠ 0 := by omega
    simp only [hv, hml, hm.ne', hl.ne', ite_false]
    have := (abs_le.mp (h m l hm hl)).2
    linarith
  have hbdd : BddBelow (range fun n => v n / n) := by
    refine ⟨min 0 (a 1 - κ), ?_⟩
    rintro _ ⟨n, rfl⟩
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [hv]
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    simp only [hv, hn.ne', ite_false]
    rw [le_div_iff₀ hn']
    have := h.lower n hn
    have : (n : ℝ) * min 0 (a 1 - κ) ≤ n * (a 1 - κ) :=
      mul_le_mul_of_nonneg_left (min_le_right _ _) hn'.le
    linarith
  refine ⟨hsub.lim, ?_, ?_⟩
  · have hT := hsub.tendsto_lim hbdd
    have hκn : Tendsto (fun n : ℕ => κ / (n : ℝ)) atTop (𝓝 0) :=
      tendsto_const_nhds.div_atTop tendsto_natCast_atTop_atTop
    have := hT.sub hκn
    rw [sub_zero] at this
    refine this.congr' ?_
    filter_upwards [eventually_ne_atTop 0] with n hn
    simp only [hv, hn, ite_false]
    ring
  · intro n hn
    have hn0 : n ≠ 0 := by omega
    have hn' : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn0
    have := hsub.lim_le_div hbdd hn0
    simp only [hv, hn0, ite_false] at this
    rw [le_div_iff₀ hn'] at this
    linarith

/-- **Fekete's lemma with a constant.** If `|a (m + l) - a m - a l| ≤ κ` for all `m, l ≥ 1`, then
`a n / n → W` for some `W`, and `n W - κ ≤ a n ≤ n W + κ` for every `n ≥ 1`
(Lemma 4: `m W_c - κ ≤ E V_m ≤ m W_c + κ`). -/
theorem fekete_quasiAdditive {a : ℕ → ℝ} {κ : ℝ} (h : QuasiAdditive a κ) :
    ∃ W : ℝ, Tendsto (fun n : ℕ => a n / n) atTop (𝓝 W) ∧
      ∀ n : ℕ, 1 ≤ n → (n : ℝ) * W - κ ≤ a n ∧ a n ≤ (n : ℝ) * W + κ := by
  obtain ⟨W, hW, hlow⟩ := h.exists_lim_le
  obtain ⟨W', hW', hlow'⟩ := h.neg.exists_lim_le
  have hneg : Tendsto (fun n : ℕ => -a n / n) atTop (𝓝 (-W)) := by
    simpa [neg_div] using hW.neg
  have hWW : W' = -W := tendsto_nhds_unique hW' hneg
  refine ⟨W, hW, fun n hn => ⟨by linarith [hlow n hn], ?_⟩⟩
  have := hlow' n hn
  rw [hWW] at this
  linarith

/-- The consequence used in Appendix B: `(a m + κ) / m ≤ W + 2κ / m`. -/
theorem fekete_upper_rate {a : ℕ → ℝ} {κ W : ℝ} {m : ℕ} (hm : 1 ≤ m)
    (h : a m ≤ (m : ℝ) * W + κ) : (a m + κ) / m ≤ W + 2 * κ / m := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  rw [div_le_iff₀ hm', add_mul, div_mul_cancel₀ _ hm'.ne']
  linarith

end KellyCosts
