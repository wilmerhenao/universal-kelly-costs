import Mathlib.Dynamics.Ergodic.Function
import Mathlib.MeasureTheory.MeasurableSpace.Invariants
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

/-!
# Phase averaging (Lemma 12)

Let `T` be an ergodic measure-preserving map of a probability space and `m ≥ 1`. For an integrable
`f`, write `I_m` for the σ-algebra of `T^m`-invariant sets. Then

  `(1/m) Σ_{r<m} E[f | I_m] ∘ T^r = E f`  almost surely.

The left side is `T`-invariant because shifting by one permutes the phases cyclically
(`E[f | I_m] ∘ T^m = E[f | I_m]`), so it is a.s. constant by ergodicity; integrating identifies the
constant.

The file proves this in three steps:
* `phase_sum_comp`: the cyclic identity, pointwise, for any `g` with `g (T^m x) = g x` at `x`;
* `phase_average`: the a.s. statement for any integrable `g` with `g ∘ T^m =ᵐ g`;
* `phase_average_condExp`: the conditional expectation identity, with `g = E[f | I_m]`.
-/

open MeasureTheory Filter Finset

namespace KellyCosts

variable {α : Type*} [mα : MeasurableSpace α] {μ : Measure α} {T : α → α}

omit mα in
/-- Cyclic identity: if `g (T^m x) = g x`, the phase sum at `T x` equals the phase sum at `x`. -/
lemma phase_sum_comp (g : α → ℝ) (m : ℕ) (x : α) (hx : g (T^[m] x) = g x) :
    ∑ r ∈ range m, g (T^[r] (T x)) = ∑ r ∈ range m, g (T^[r] x) := by
  have h1 : ∑ r ∈ range m, g (T^[r] (T x)) = ∑ r ∈ range m, g (T^[r + 1] x) := by
    refine sum_congr rfl fun r _ => ?_
    rw [Function.iterate_succ_apply]
  have h2 := sum_range_succ' (fun r => g (T^[r] x)) m
  have h3 := sum_range_succ (fun r => g (T^[r] x)) m
  simp only [Function.iterate_zero, id] at h2
  rw [h1]
  linarith

/-- **Phase averaging.** If `T` is ergodic for the probability measure `μ`, `m ≥ 1`, and `g` is
integrable with `g ∘ T^m = g` a.e., then `(1/m) Σ_{r<m} g ∘ T^r = ∫ g` a.e. -/
theorem phase_average [IsProbabilityMeasure μ] (hT : Ergodic T μ) {g : α → ℝ}
    (hg : Integrable g μ) {m : ℕ} (hm : 1 ≤ m) (hgm : g ∘ T^[m] =ᵐ[μ] g) :
    (fun x => (1 / (m : ℝ)) * ∑ r ∈ range m, g (T^[r] x)) =ᵐ[μ] fun _ => ∫ x, g x ∂μ := by
  have hmp : MeasurePreserving T μ μ := hT.toMeasurePreserving
  set F : α → ℝ := fun x => ∑ r ∈ range m, g (T^[r] x) with hF
  have hint : ∀ r, Integrable (fun x => g (T^[r] x)) μ := fun r =>
    (hmp.iterate r).integrable_comp_of_integrable hg
  have hFint : Integrable F μ := integrable_finsetSum _ fun r _ => hint r
  -- `F` is invariant under `T`, a.e.
  have hinv : F ∘ T =ᵐ[μ] F := by
    filter_upwards [hgm] with x hx
    exact phase_sum_comp g m x hx
  obtain ⟨c, hc⟩ := hT.ae_eq_const_of_ae_eq_comp_ae hFint.aestronglyMeasurable hinv
  -- identify the constant by integrating
  have hiter : ∀ r, ∫ x, g (T^[r] x) ∂μ = ∫ x, g x ∂μ := fun r => by
    have := (hmp.iterate r)
    rw [← integral_map this.aemeasurable (by rw [this.map_eq]; exact hg.aestronglyMeasurable),
      this.map_eq]
  have hIF : ∫ x, F x ∂μ = m * ∫ x, g x ∂μ := by
    rw [hF, integral_finsetSum _ fun r _ => hint r]
    simp [hiter]
  have hIc : ∫ x, F x ∂μ = c := by
    rw [integral_congr_ae hc]
    simp
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast (show m ≠ 0 by omega)
  filter_upwards [hc] with x hx
  change (1 / (m : ℝ)) * F x = _
  rw [hx, Function.const_apply, ← hIc, hIF]
  field_simp

/-- **Phase averaging, Lemma 12.** With `I_m = invariants (T^[m])`,
`(1/m) Σ_{r<m} E[f | I_m] ∘ T^r = E f` a.e. No integrability hypothesis is needed: for a
non-integrable `f` Mathlib sets both `E[f | I_m]` and `∫ f` to `0`, and the identity is trivial. -/
theorem phase_average_condExp [IsProbabilityMeasure μ] (hT : Ergodic T μ) (f : α → ℝ) {m : ℕ} (hm : 1 ≤ m) :
    (fun x => (1 / (m : ℝ)) *
        ∑ r ∈ range m, (μ[f | MeasurableSpace.invariants (T^[m])]) (T^[r] x))
      =ᵐ[μ] fun _ => ∫ x, f x ∂μ := by
  have hI : MeasurableSpace.invariants (T^[m]) ≤ mα := MeasurableSpace.invariants_le _
  have hgm : (μ[f | MeasurableSpace.invariants (T^[m])]) ∘ T^[m]
      = μ[f | MeasurableSpace.invariants (T^[m])] :=
    MeasurableSpace.comp_eq_of_measurable_invariants stronglyMeasurable_condExp.measurable
  have h := phase_average hT integrable_condExp hm (Filter.EventuallyEq.of_eq hgm)
  rwa [integral_condExp hI] at h

/-! ### Discrete form -/

omit mα in
/-- The cyclic sum of an `m`-periodic sequence is invariant under a shift by one. -/
theorem phase_shift_sum {g : ℕ → ℝ} {m : ℕ} (hg : ∀ r, g (r + m) = g r) :
    ∑ r ∈ range m, g (r + 1) = ∑ r ∈ range m, g r := by
  have h1 := sum_range_succ' g m
  have h2 := sum_range_succ g m
  have h3 : g m = g 0 := by simpa using hg 0
  linarith

omit mα in
/-- The best phase: some `r < m` is at least the average over the `m` phases. -/
theorem exists_phase_ge_avg {m : ℕ} (hm : 1 ≤ m) (g : ℕ → ℝ) :
    ∃ r < m, (∑ r ∈ range m, g r) / m ≤ g r := by
  by_contra hcon
  simp only [not_exists, not_and, not_le] at hcon
  have hne : (range m).Nonempty := nonempty_range_iff.mpr (by omega)
  have hlt := sum_lt_sum_of_nonempty hne fun r hr => hcon r (mem_range.mp hr)
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  rw [sum_const, card_range, nsmul_eq_mul, mul_div_cancel₀ _ hm'.ne'] at hlt
  exact lt_irrefl _ hlt

end KellyCosts
