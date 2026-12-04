# Results

Final numeric results of *Fix One Property, Keep the Rest*. The success results are derived from four result summaries (`json/`); `csv/` holds the same numbers as flat tables, one row per method, oracle and budget, together with the tables of oracle quality, oracle validity, task statistics, baseline tuning and the larger edit space. Checkpoints and raw run traces are not part of the repository.

Success@B is the share of tasks solved within B distinct oracle queries, read from one trace per task and reported for B = 1…40. *main* = solved under the main oracle, *robust* = also confirmed by the held-out audit oracle. Every curve comes with a 95 % parent-clustered bootstrap interval (`ci_lo`, `ci_hi`, 500 resamples). Differences between two methods are paired on tasks.

## Setting of each file group

| group | tasks | parents | seeds per editor | baselines |
|---|---|---|---|---|
| main line (40 fragments, up to n edits) and its ablations | 4,000 (frozen S4000: 1,000 test parents x 4 goals) | 1,000 | 3 (graph and Qwen) | random, GA, BO: one run each |
| six-property shift (7 request sets never seen in training; Tg, Egc, Eea, Td, rho, CED) | 4,000 | 1,000 | graph 3, Qwen 2 | one run each |
| fused-ring shift (zero-shot, main-line editors) | 4,000 | 1,000 | 3 | one run each |
| Claude Sonnet comparisons (`*_claude_subset_S300.csv`) | 300 (subset of the 4,000) | | all other methods on the same 300 tasks | |

## Files

| file | content | paper |
|---|---|---|
| `csv/table1_main.csv` | success@2/5/20/40, main and robust, of all nine methods | Table 1 |
| `csv/main_line_success_curves.csv` | full success@B curves (B = 1…40) of every method of the main line: random, GA, BO, graph and Qwen editors as SFT, + long-chain training (`dsft`), + two-oracle RL (`drl`), two-edit RL (`rl`), and the control arm without chain data (`c2`) | efficiency figure, appendix full tables |
| `csv/edit_cap_success_curves.csv` | the same for edit caps K = 2, 3, n | edit-cap table, chain-length figure |
| `csv/edit_cap_paired_difference.csv` | paired gain of K = n and K = 3 over K = 2 | edit-cap analysis |
| `csv/library_19_vs_40_success_curves.csv`, `library_paired_difference.csv` | every method with the 19- and the 40-fragment library, and the paired difference 40 minus 19 | library figure |
| `csv/long_chain_paired_difference.csv` | paired gains of long-chain training, of RL, and against the control arm | chain-training and robustness analyses |
| `csv/chain_depth_shares.csv` | share of first solving structures and of queried structures by number of edits (1, 2, 3, 4+) and overall success@40 | chain-depth figure |
| `csv/claude_subset_S300.csv`, `claude_cost.csv` | Claude Sonnet on the 300-task subset next to all other methods on the same tasks; cost and illegal-proposal rate of the three Claude runs | efficiency figure (Claude), Claude appendix |
| `csv/by_sites.csv`, `by_goal_type.csv`, `by_number_of_fixed_properties.csv` | success@5/20/40 by number of sites (1…8), by requested property set, by number of properties to fix | sites, goals appendix figures |
| `csv/queries_to_solve.csv` | queries needed to reach 25 / 50 / 70 % success with interval (empty = not reached within 40 queries) | queries-to-solve figure |
| `csv/expert_iteration_rounds.csv` | success@5/20/40 after SFT and after each of the three expert-iteration rounds | expert-iteration figure |
| `csv/six_property_success_curves.csv`, `six_property_paired_difference.csv`, `six_property_by_request_set.csv`, `six_property_claude_subset_S300.csv` | six-property shift: curves, paired differences between editors and baselines, mean success over B in {2, 5, 20, 40} per request set, Claude subset | transfer figure |
| `csv/fused_ring_success_curves.csv`, `fused_ring_claude_subset_S300.csv` | fused-ring shift: curves and Claude subset | transfer figure |
| `csv/audit_confirmation_share.csv` | share of the main-oracle solutions that the audit oracle confirms, per method and budget (the nine methods of Table 1) | robustness figure (b), "audit oracle confirms" |
| `csv/oracle_accuracy_test_fold.csv`, `oracle_sign_accuracy_test_fold.csv` | accuracy of the main, partner and audit oracle on the 14,597 held-out parent-child pairs of the family-disjoint test fold: static and change MAE (with the error of predicting no change), R2 of the Tg change, share of pairs with the correct sign of the change by size of the true change | appendix, Oracles |
| `csv/validity_summary.csv`, `validity_sign_agreement_by_size.csv`, `validity_child_ranking.csv` | agreement of the oracle with measurements: Tg change (14,167 measured one-edit pairs) and band-gap / electron-affinity change (DFT, 6,289 / 12,056 pairs): Pearson r, share with the predicted sign (overall and by size of the predicted change, with intervals), and the share of tasks in which the top-ranked measured child moves Tg in the measured direction, for random, oracle and editor rankings | validity figure, section "Agreement of the oracle with measurements" |
| `csv/parents_and_tasks_by_sites.csv`, `polyone_split_sizes.csv`, `goal_scales.csv` | parents per number of editable sites (train / validation / tabulated test of the 40-fragment line, live test parents and the 4,000 live tasks; mean 4.2 sites) and polyOne rows per fold; goal scale sigma and parent mean / sd of Tg, Egc, Eea | appendix, Tasks, goals and oracles |
| `csv/edit_space_sizes.csv` | N_j = C(n, j) m^j and the cumulative size for 1 to 8 sites and 19 / 40 fragments | edit-space equation, search-space figure |
| `csv/larger_edit_space_structures_per_parent.csv`, `larger_edit_space_solvable_share.csv` | structures per parent one, two and three edits away (19 fragments) and the share of tasks with any solution within two and within three edits, overall and by number of sites, main and robust | appendix, Larger edit spaces |
| `csv/baseline_tuning_grid_validation.csv` | validation scores (success@5/10/20/50 and their mean) of the 8 genetic-algorithm and 12 Bayesian-optimisation configurations per library, selected configuration marked; the selected hyper-parameters are in `configs/baseline_hp_*.json` | appendix, Baselines |
| `csv/live_vs_tabulated_two_edit_control.csv` | the four editors on the same tasks evaluated live with edit cap 2 and on the tabulated two-edit trees, success@2/5/20/50 (40 fragments; differences at most 0.014) | appendix, Live evaluation |
| `json/worked_example.json` | the worked example of Fig. 1: task, goal windows, parent and edited structures with oracle values | Fig. 1 |
| `json/results.json` | main-line aggregate (curves B = 1…50 incl. 19-fragment runs, paired differences, depth shares, Claude) | source of the main-line CSVs |
| `json/extra.json` | by sites, goals, fixed properties; queries to solve; expert-iteration rounds | source of the corresponding CSVs |
| `json/sixprop40_summary.json`, `json/fused40_summary.json` | summaries of the two shifts written by `eval/summarize_shift.py` | source of the shift CSVs |

Method ids: `random`, `ga`/`gat` (genetic algorithm; `gat` is the version tuned for up to n edits and used in the main line), `bo`/`bot` (Bayesian optimisation, same convention), `graph_*` and `qwen_*` for the two editors with the suffixes `sft`, `rl`, `dsft`, `drl`, `c2` above, `claude`.

The CSVs are the budget-1…40 slice of the JSON files, with identical values. The JSON files are produced from the raw traces by `figures/scripts/aggregate.py` and `extra_analysis.py` and by `eval/summarize_shift.py`; `figures/run_all.sh` turns them into every figure, table and number of the paper.

## Headline numbers (40 fragments, up to n edits, 4,000 tasks)

| method | success@2 | @5 | @20 | @40 | robust @5 |
|---|---|---|---|---|---|
| Qwen3-1.7B editor, + two-oracle RL | 0.497 | 0.655 | 0.735 | 0.753 | 0.418 |
| Bayesian optimisation | 0.109 | 0.259 | 0.582 | 0.678 | 0.138 |
| Genetic algorithm | 0.100 | 0.209 | 0.460 | 0.581 | 0.111 |
| Random | 0.109 | 0.206 | 0.355 | 0.429 | 0.103 |

* Five editor queries solve more tasks (0.655) than twenty BO queries (0.582).
* The editor needs 3 queries to solve half of the tasks; BO needs 14, GA 26.
* On the 300-task Claude subset the editor reaches 0.690 / 0.774 / 0.796 at 5 / 20 / 40 queries, Claude Sonnet 0.387 / 0.637 / 0.763, BO 0.260 / 0.617 / 0.727; robust success at 40: editor 0.618, Claude 0.313.
* Six-property shift, Qwen two-oracle RL against BO at 2 / 5 / 20 / 40 queries: 0.363 / 0.508 / 0.603 / 0.621 against 0.068 / 0.169 / 0.456 / 0.563.
* Zero-shot fused-ring parents, Qwen editor against BO at 2 / 5 / 40 queries: 0.425 / 0.586 / 0.695 against 0.114 / 0.261 / 0.659.
* Claude Sonnet spend of the three comparisons: 160.82 USD (main line) + 177.36 USD (fused rings) + 259.78 USD (six properties) = 597.96 USD (`csv/claude_cost.csv`).
