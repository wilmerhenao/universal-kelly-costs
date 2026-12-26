# Universal Kelly with proportional transaction costs

Replication code for **Universally Consistent Portfolio Selection With Proportional Transaction Costs** by Wilmer Emisser Henao.

When trading is costly, how much growth does an investor lose by learning the return law? The Python examples compare trading policies in fully specified markets. Lean 4 checks selected steps of the mathematical argument. The two parts run independently.

## Reproduce Table I and Figures 1–7

Run from the repository root with Python 3.11–3.14 and Make. The tested environment uses Python 3.14.4, NumPy 2.3.5, Matplotlib 3.10.7 and the Liberation Serif font. Install Liberation Serif to match the figure typography. The examples use synthetic returns and require no data download.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
make reproduce
```

| Command | Result |
| --- | --- |
| `make test` | Runs the 25 unit tests, including direct maximization on small trees and independent transaction budget checks. |
| `make table` | Solves the learning example and checks all four rows against [Table I](reference/table-I.csv) at the displayed precision. |
| `make figures` | Writes seven vector PDFs to `output/figures/`. Figure 6 solves the learning problem at 19 horizons. |
| `make diagnostics` | Runs additional timing, horse-race, block-value and fee-sensitivity checks, including seeded simulations. |

The first three commands make up `make reproduce`. For a quick calculation, try `python3 numerics/learning_horizon.py --grid 100 --horizons 10 50`.

In [the learning example](numerics/learning_horizon.py), the stock rises by 20% with probability 0.55 and otherwise falls by 20%. Trades incur a 1% fee. Both investors start with half their wealth in stock. The informed investor knows the probability, while the learner uses Laplace forecasts. The default grid has 4,000 equal intervals. The program reports expected log wealth per period times 10,000. It computes the gap before rounding and prints an additional best fixed-weight benchmark. The CSV is read only after the calculations finish.

[The figure script](numerics/universal_figures.py) generates the trading decision, netting, block phases, horse race, coding loss, learning curve and timing bounds, in paper order. The script accepts `--output DIR`.

## Check the Lean proofs

Install [elan](https://github.com/leanprover/elan) and Git. The toolchain and manifest pin Lean and Mathlib to v4.36.0. Fetch the Mathlib cache once, then run the build and source audit.

```sh
(cd lean && lake exe cache get)
make lean
```

The table identifies the steps checked in the `KellyCosts` namespace. The theorem numbers refer to the manuscript.

| Paper | Source | What the declarations establish |
| --- | --- | --- |
| Proposition 1 | [Cost.lean](lean/KellyCosts/Cost.lean) | `exists_root` and `eq_gamma_of` identify the retention factor. `abs_log_gamma_sub_le`, `gamma_triangle` and `abs_log_gamma_start_le` bound changes in log retention and the cost of trading through an intermediate portfolio. |
| Lemma 2 | [Netting.lean](lean/KellyCosts/Netting.lean) | `netting` and `master_dominates` give feasibility and pathwise dominance for summable accounts with nonnegative price relatives. The paper supplies the measurability argument. |
| Lemma 4 | [Fekete.lean](lean/KellyCosts/Fekete.lean) | Given near-additivity, `fekete_quasiAdditive` yields the limit and finite-block error bound. Appendix A establishes near-additivity by pasting plans. |
| Lemma 5 | [CostRate.lean](lean/KellyCosts/CostRate.lean) | `gamma_antitone_rate` and `abs_log_gamma_rate_sub_le_kappa` compare one trade at two fee rates. `abs_lim_sub_le` transfers a bound to limits. The Lean file names the larger rate `c`. |
| Lemma 12 | [Phase.lean](lean/KellyCosts/Phase.lean) | `phase_average_condExp` proves the almost-sure conditional expectation identity for an ergodic map. `exists_phase_ge_avg` finds a phase at least as good as the average. Lean numbers phases from zero. |

The full proofs of Theorems 13 and 17 remain in the paper. [Axioms.lean](lean/KellyCosts/Axioms.lean) checks the axiom dependencies of 36 declarations at build time. Each uses only `propext`, `Classical.choice` and `Quot.sound`. The [source audit](lean/scripts/audit.sh) also checks for proof placeholders and newly declared axioms.

## Citation

Henao, Wilmer Emisser (2026). *Universally Consistent Portfolio Selection With Proportional Transaction Costs*. Working paper.

[Replication code and Lean proofs (`fb685ec`)](https://github.com/wilmerhenao/universal-kelly-costs/tree/fb685ec567e920a2fb2eeb9604447374334f6cb1)
