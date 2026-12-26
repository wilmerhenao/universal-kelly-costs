import KellyCosts.Cost
import Mathlib.Topology.Algebra.InfiniteSum.Real
import Mathlib.Analysis.Normed.Group.InfiniteSum

/-!
# Netting across accounts (Lemma 2)

Dollar holdings are vectors `Fin d → ℝ`; a trade from `H` to `B` is
`Feasible` when `tot B + c ‖B - H‖_R = tot H` (`KellyCosts.Feasible`).

* `exists_feasible_addAt`: if a target `B` is affordable with room to spare,
  `tot B + c ‖B - H‖_R ≤ tot H`, then adding `t ≥ 0` dollars of a fixed asset `j` to `B` makes the
  trade exactly feasible (the map `t ↦ tot + cost` is continuous, increases with slope at least
  `1 - c`, so the intermediate value theorem applies).
* `netting`: countably many accounts trade feasibly from `H_e` to `B_e`, and a master holds
  `Σ_e H_e + s` with a surplus `s ≥ 0`. Then the master can trade feasibly to
  `Σ_e B_e + s + t e_j` for some `t ≥ 0` (subadditivity of the norm; the sums converge absolutely).
* `master_dominates`: by induction over time, with the surplus carried forward and the market
  moving all holdings by nonnegative relatives `X_n`, a master account exists whose every trade is
  feasible, whose holdings dominate `Σ_e` of the sub-accounts' componentwise, and whose wealth is
  at least the sum of their wealths: `S_n(M_c) ≥ Σ_e S_n(e)`.
-/

open Finset Set

namespace KellyCosts

variable {d : ℕ} {c : ℝ} (R : Finset (Fin d))

/-- `B` plus `t` dollars of asset `j`. -/
def addAt (B : Fin d → ℝ) (j : Fin d) (t : ℝ) : Fin d → ℝ :=
  fun i => B i + t * (Pi.single j (1 : ℝ) : Fin d → ℝ) i

lemma tot_addAt (B : Fin d → ℝ) (j : Fin d) (t : ℝ) : tot (addAt B j t) = tot B + t := by
  unfold tot addAt
  rw [sum_add_distrib, ← mul_sum]
  simp

/-- `t ↦ tot (B + t e_j) + c ‖B + t e_j - H‖_R`. -/
def nettingFn (c : ℝ) (H B : Fin d → ℝ) (j : Fin d) (t : ℝ) : ℝ :=
  tot B + t + c * ∑ i ∈ R, |B i + t * (Pi.single j (1 : ℝ) : Fin d → ℝ) i - H i|

lemma feasible_addAt_iff {H B : Fin d → ℝ} {j : Fin d} {t : ℝ} :
    Feasible c R H (addAt B j t) ↔ nettingFn R c H B j t = tot H := by
  unfold Feasible nettingFn rnorm
  rw [tot_addAt]
  simp [addAt]

lemma nettingFn_continuous (H B : Fin d → ℝ) (j : Fin d) : Continuous (nettingFn R c H B j) := by
  unfold nettingFn; fun_prop

lemma nettingFn_zero (H B : Fin d → ℝ) (j : Fin d) :
    nettingFn R c H B j 0 = tot B + c * rnorm R (B - H) := by
  simp [nettingFn, rnorm]

lemma nettingFn_slope (hc0 : 0 ≤ c) (H B : Fin d → ℝ) (j : Fin d) {t : ℝ} (ht : 0 ≤ t) :
    nettingFn R c H B j 0 + (1 - c) * t ≤ nettingFn R c H B j t := by
  have he := single_inSimplex (d := d) j
  have hterm : ∀ i ∈ R, |B i + 0 * (Pi.single j (1 : ℝ) : Fin d → ℝ) i - H i| ≤
      |B i + t * (Pi.single j (1 : ℝ) : Fin d → ℝ) i - H i| +
        t * (Pi.single j (1 : ℝ) : Fin d → ℝ) i := fun i _ => by
    have := abs_sub_abs_le_abs_sub (B i + 0 * (Pi.single j (1 : ℝ) : Fin d → ℝ) i - H i)
      (B i + t * (Pi.single j (1 : ℝ) : Fin d → ℝ) i - H i)
    have e : B i + 0 * (Pi.single j (1 : ℝ) : Fin d → ℝ) i - H i
        - (B i + t * (Pi.single j (1 : ℝ) : Fin d → ℝ) i - H i)
        = -(t * (Pi.single j (1 : ℝ) : Fin d → ℝ) i) := by ring
    rw [e, abs_neg, abs_of_nonneg (mul_nonneg ht (he.1 i))] at this
    linarith
  have hS := sum_le_sum hterm
  rw [sum_add_distrib, ← mul_sum] at hS
  have h1 : t * ∑ i ∈ R, (Pi.single j (1 : ℝ) : Fin d → ℝ) i ≤ t :=
    mul_le_of_le_one_right ht (sum_le_one_of_inSimplex R he)
  have := mul_le_mul_of_nonneg_left hS hc0
  unfold nettingFn
  nlinarith

/-- One master account: if `B` is affordable with room to spare, topping it up with `t ≥ 0`
dollars of asset `j` makes the trade exactly feasible. -/
theorem exists_feasible_addAt (hc0 : 0 ≤ c) (hc1 : c < 1) {H B : Fin d → ℝ}
    (h0 : tot B + c * rnorm R (B - H) ≤ tot H) (j : Fin d) :
    ∃ t, 0 ≤ t ∧ Feasible c R H (addAt B j t) := by
  have hc' : 0 < 1 - c := by linarith
  have hf0 : nettingFn R c H B j 0 ≤ tot H := by rw [nettingFn_zero]; exact h0
  set f := nettingFn R c H B j
  set T := (tot H - f 0) / (1 - c)
  have hT : 0 ≤ T := div_nonneg (by linarith) hc'.le
  have hfT : tot H ≤ f T := by
    have := nettingFn_slope R hc0 H B j hT
    have e : (1 - c) * T = tot H - f 0 := by
      simp only [T]; field_simp
    linarith
  obtain ⟨t, ht, hft⟩ :=
    intermediate_value_Icc hT (nettingFn_continuous R H B j).continuousOn ⟨hf0, hfT⟩
  exact ⟨t, ht.1, (feasible_addAt_iff R).2 hft⟩

/-- **Netting.** Countably many accounts trade feasibly from `H e` to `B e`, with absolutely
convergent sums. A master holding `Σ_e H e + s`, with `s ≥ 0`, can trade feasibly to
`Σ_e B e + s + t e_j` for some `t ≥ 0`. (The sign of `s` is not needed here, since `s` cancels in
the cost; `s ≥ 0` matters only for the domination in `master_dominates`.) -/
theorem netting {ι : Type*} (hc0 : 0 ≤ c) (hc1 : c < 1) (H B : ι → Fin d → ℝ)
    (hH : ∀ i, Summable fun e => H e i) (hB : ∀ i, Summable fun e => B e i)
    (hfeas : ∀ e, Feasible c R (H e) (B e)) (s : Fin d → ℝ) (j : Fin d) :
    ∃ t, 0 ≤ t ∧ Feasible c R (fun i => ∑' e, H e i + s i)
      (addAt (fun i => ∑' e, B e i + s i) j t) := by
  apply exists_feasible_addAt R hc0 hc1 _ j
  have habs : ∀ i, Summable fun e => |B e i - H e i| := fun i => ((hB i).sub (hH i)).abs
  -- the cost of the netted trade is at most the sum of the costs
  have hR : rnorm R ((fun i => ∑' e, B e i + s i) - fun i => ∑' e, H e i + s i) ≤
      ∑' e, rnorm R (B e - H e) := by
    unfold rnorm
    simp only [Pi.sub_apply]
    rw [Summable.tsum_finsetSum fun i _ => habs i]
    refine sum_le_sum fun i _ => ?_
    have e : ∑' e, B e i + s i - (∑' e, H e i + s i) = ∑' e, (B e i - H e i) := by
      rw [(hB i).tsum_sub (hH i)]; ring
    rw [e]
    have := norm_tsum_le_tsum_norm (f := fun e => B e i - H e i)
      (by simpa [Real.norm_eq_abs] using habs i)
    simpa [Real.norm_eq_abs] using this
  have htot : ∀ (A : ι → Fin d → ℝ), (∀ i, Summable fun e => A e i) →
      tot (fun i => ∑' e, A e i + s i) = ∑' e, tot (A e) + tot s := by
    intro A hA
    unfold tot
    rw [sum_add_distrib, Summable.tsum_finsetSum fun i _ => hA i]
  have hsumB : Summable fun e => tot (B e) := by
    unfold tot; exact summable_sum fun i _ => hB i
  have hsumR : Summable fun e => rnorm R (B e - H e) := by
    unfold rnorm; simp only [Pi.sub_apply]; exact summable_sum fun i _ => habs i
  have hkey : ∑' e, tot (B e) + c * ∑' e, rnorm R (B e - H e) = ∑' e, tot (H e) := by
    rw [← tsum_mul_left, ← hsumB.tsum_add (hsumR.mul_left c)]
    exact tsum_congr hfeas
  rw [htot B hB, htot H hH]
  have := mul_le_mul_of_nonneg_left hR hc0
  linarith

/-- The master's wealth is at least the total wealth of the sub-accounts when its holdings
dominate their sum componentwise. -/
lemma tsum_tot_le {ι : Type*} {H : ι → Fin d → ℝ} (hH : ∀ i, Summable fun e => H e i)
    {M : Fin d → ℝ} (hdom : ∀ i, ∑' e, H e i ≤ M i) : ∑' e, tot (H e) ≤ tot M := by
  unfold tot
  rw [Summable.tsum_finsetSum fun i _ => hH i]
  exact sum_le_sum fun i _ => hdom i

/-- **Fund of funds over time.** Sub-accounts `e` trade feasibly from `H e n` to `B e n` at each
time `n`, and the market multiplies holdings by `X n ≥ 0`: `H e (n+1) = B e n ⊙ X n`. Then there is
a master account, starting from `Σ_e H e 0`, whose every trade is feasible, which follows the same
market, and whose holdings dominate `Σ_e H e n` componentwise at every time; in particular its
wealth is at least `Σ_e tot (H e n)`. -/
theorem master_dominates {ι : Type*} (hc0 : 0 ≤ c) (hc1 : c < 1) (X : ℕ → Fin d → ℝ)
    (hX : ∀ n i, 0 ≤ X n i) (H B : ι → ℕ → Fin d → ℝ)
    (hH : ∀ n i, Summable fun e => H e n i) (hB : ∀ n i, Summable fun e => B e n i)
    (hfeas : ∀ e n, Feasible c R (H e n) (B e n))
    (hmove : ∀ e n i, H e (n + 1) i = B e n i * X n i) (j : Fin d) :
    ∃ M BM : ℕ → Fin d → ℝ,
      (M 0 = fun i => ∑' e, H e 0 i) ∧
      (∀ n, Feasible c R (M n) (BM n)) ∧
      (∀ n i, M (n + 1) i = BM n i * X n i) ∧
      (∀ n i, ∑' e, H e n i ≤ M n i) ∧
      (∀ n, ∑' e, tot (H e n) ≤ tot (M n)) := by
  have step : ∀ (n : ℕ) (v : Fin d → ℝ), ∃ t, 0 ≤ t ∧
      Feasible c R (fun i => ∑' e, H e n i + v i) (addAt (fun i => ∑' e, B e n i + v i) j t) :=
    fun n v => netting R hc0 hc1 (fun e => H e n) (fun e => B e n) (hH n) (hB n)
      (fun e => hfeas e n) v j
  choose! T hT0 hTf using step
  -- the surplus, carried forward and moved by the market
  let s : ℕ → Fin d → ℝ := fun n => Nat.rec (motive := fun _ => Fin d → ℝ) 0
    (fun n v i => (v i + T n v * (Pi.single j (1 : ℝ) : Fin d → ℝ) i) * X n i) n
  have hs0 : s 0 = 0 := rfl
  have hsS : ∀ n, s (n + 1) =
      fun i => (s n i + T n (s n) * (Pi.single j (1 : ℝ) : Fin d → ℝ) i) * X n i := fun _ => rfl
  have hsnn : ∀ n i, 0 ≤ s n i := by
    intro n
    induction n with
    | zero => intro i; simp [hs0]
    | succ n ih =>
      intro i
      rw [hsS]
      exact mul_nonneg (add_nonneg (ih i) (mul_nonneg (hT0 n (s n))
        ((single_inSimplex j).1 i))) (hX n i)
  have hdom : ∀ n i, ∑' e, H e n i ≤ ∑' e, H e n i + s n i := fun n i => by
    linarith [hsnn n i]
  refine ⟨fun n i => ∑' e, H e n i + s n i,
    fun n => addAt (fun i => ∑' e, B e n i + s n i) j (T n (s n)), ?_, ?_, ?_, hdom, ?_⟩
  · funext i; simp [hs0]
  · intro n; exact hTf n (s n)
  · intro n i
    simp only [addAt]
    rw [hsS]
    simp_rw [hmove]
    rw [tsum_mul_right]
    ring
  · intro n
    exact tsum_tot_le (fun i => hH n i) (hdom n)

/-! ### Finite forms -/

/-- subadditivity of the cost over finitely many accounts. -/
theorem cost_sum_le {ι : Type*} (s : Finset ι) (hc0 : 0 ≤ c) (H B : ι → Fin d → ℝ) :
    c * ∑ i, |∑ e ∈ s, B e i - ∑ e ∈ s, H e i| ≤ ∑ e ∈ s, c * ∑ i, |B e i - H e i| := by
  rw [← mul_sum]
  refine mul_le_mul_of_nonneg_left ?_ hc0
  rw [sum_comm]
  refine sum_le_sum fun i _ => ?_
  rw [← sum_sub_distrib]
  exact abs_sum_le_sum_abs _ _

/-- `g t = T₀ + t + c Σ_i |V i + t δ_j i|` reaches any level `S ≥ g 0` at some `t ≥ 0`. -/
theorem exists_level (hc0 : 0 ≤ c) (hc1 : c < 1) (T₀ S : ℝ) (V : Fin d → ℝ) (j : Fin d)
    (h0 : T₀ + 0 + c * ∑ i, |V i + 0 * (Pi.single j (1 : ℝ) : Fin d → ℝ) i| ≤ S) :
    ∃ t, 0 ≤ t ∧ T₀ + t + c * ∑ i, |V i + t * (Pi.single j (1 : ℝ) : Fin d → ℝ) i| = S := by
  -- `g = nettingFn (with `H = 0`, `B = V`) shifted by the constant `T₀ - tot V`
  have hg : ∀ t, T₀ + t + c * ∑ i, |V i + t * (Pi.single j (1 : ℝ) : Fin d → ℝ) i|
      = nettingFn univ c 0 V j t + (T₀ - tot V) := fun t => by
    simp only [nettingFn, Pi.zero_apply, sub_zero]; ring
  have hc' : 0 < 1 - c := by linarith
  rw [hg] at h0
  set T := (S - (nettingFn univ c 0 V j 0 + (T₀ - tot V))) / (1 - c)
  have hT : 0 ≤ T := div_nonneg (by linarith) hc'.le
  have hslope := nettingFn_slope univ hc0 0 V j hT
  have e : (1 - c) * T = S - (nettingFn univ c 0 V j 0 + (T₀ - tot V)) := by
    simp only [T]; field_simp
  have hcont : Continuous fun t => nettingFn univ c 0 V j t + (T₀ - tot V) :=
    (nettingFn_continuous univ 0 V j).add continuous_const
  obtain ⟨t, ht, hft⟩ := intermediate_value_Icc hT hcont.continuousOn ⟨h0, by linarith⟩
  exact ⟨t, ht.1, (hg t).trans hft⟩

end KellyCosts
