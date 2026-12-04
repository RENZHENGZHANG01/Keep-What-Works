# Keep What Works: code

Code of *Fix One Property, Keep the Rest: Query-Efficient Learned Editing of Polymer Side Chains*. A learned editor (graph network or Qwen3-1.7B with LoRA) replaces side chains of a polymer repeat unit by library fragments until a property oracle reports that all requested properties lie in their target windows, using few oracle queries. This repository holds everything that produces the experiments of the paper; the final numeric results are stored in `results/`, and `figures/` redraws every figure and table of the paper from them.

The full study description (task, data, oracles, models, every hyper-parameter, evaluation protocol, results, compute, pitfalls, how to extend) is in [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md).

## Layout

| directory | content |
|---|---|
| `kww/` | the package: edit rules (`editor`, `chem`, `tree`), goals and tabulated trees (`tasks`), oracles (`oracle`, `pbcommon`), graph editor (`policy`) and language editor (`qwenpolicy`), live environment (`live`), tabulated rollouts (`evalpol`), all locations and switches (`paths`) |
| `data_prep/` | polyOne rows, folds, parents, edit trees, featurised states, goal scales |
| `oracles/` | main oracle PB3 (polyBERT fingerprints + 3 MLP heads), partner and audit oracles TF-A / TF-B, labelling of the trees, oracle fidelity on held-out edit pairs |
| `train/` | supervised stage, two-oracle reinforcement learning (graph and Qwen), `long_chain/`: expert iteration, placebo arm, live reinforcement learning |
| `eval/` | frozen 4,000-task test set, live evaluation of editors, search baselines (random, GA, BO) with their tuning, Claude baseline, summaries |
| `shifts/` | test sets of the two shifted settings: six properties, fused-ring polymers |
| `validation/` | oracle validity: measured glass transitions (PolyInfo) and quantum-chemical gap / electron affinity |
| `configs/` | environment file, search-baseline hyper-parameters (`baseline_hp_*.json`), one array list per experiment (`lists/`) |
| `slurm/` | two SLURM templates that run the lists |
| `results/` | final numeric results of the paper: result summaries (`json/`) and flat tables (`csv/`), see `results/README.md` |
| `figures/` | scripts, TikZ sources and plot data that redraw all 16 figures and 7 tables of the paper from `results/json` (`bash figures/run_all.sh`), see `figures/README.md` |

## Setup

Python 3.10; `pip install -r requirements.txt` (torch 2.6, transformers 4.56.2, peft 0.17.1, rdkit 2025.9.6, numpy 2.2.6, scipy, pyarrow). Inputs that are not part of the repository:

* polyOne parquet shards `polyOne_aa.parquet ... polyOne_hx.parquet` in `<root>/raw/polyone/` (polyOne is released under a share-alike licence that applies to derived data);
* polyBERT weights (`<root>/shared/models/polyBERT`, or `KWW_POLYBERT_WEIGHTS`) and Qwen3-1.7B (`<root>/shared/models/Qwen3-1.7B`, or `KWW_QWEN_DIR`);
* for the Claude baseline the Claude Code CLI (`claude`) with access to Claude Sonnet; for `validation/`: the PolyInfo file `TG_EXP.csv`, and for the quantum-chemical part ORCA, xTB and PySCF.

All scripts read their locations from `kww/paths.py` through three environment variables (set them with `source configs/env.sh`):

| variable | values | meaning |
|---|---|---|
| `KWW_DATA_ROOT` | directory | root of data, checkpoints, run outputs |
| `KWW_FRAGSET` | `40` (default), `19` | fragment library: 40 fragments (main line) or the first 19 (small-library ablation) |
| `KWW_SETTING` | `main`, `sixprop`, `fused` | three properties (Tg, Egc, Eea); six properties (adds Td, rho, CED); fused-ring parents with the ring policy `protect_system` |

Layout below `KWW_DATA_ROOT`: `raw/polyone/`, `shared/{oracle,polybert,models,tasks}/` (oracles, fingerprints and heads, weights, frozen test tasks), `lib19/`, `lib40/` (run directories with `data/`, `ckpt/`, `ckpt_6p/`, `deep/`, `live/`, `live_6p/`, `live_fused/`), `fused/` (data domain of the fused-ring polymers), `ext/` (validation inputs and outputs).

## Pipeline

Every stage is restartable: finished shards and result files are skipped. Commands run from the repository root, `$R` is `$KWW_DATA_ROOT`; lists are SLURM arrays (`sbatch --array=0-N slurm/array_job.sbatch configs/lists/<list>.txt`, CPU-only lists with `--gres=gpu:0`).

**1. Data (`KWW_FRAGSET=19`, run directory `lib19`).**
```
python data_prep/preprocess_polyone.py SHARD CHUNK 4          # shards 0-9, chunks 0-3 (40 array tasks) -> data/pre
python data_prep/make_split.py                                # dedupe, family-disjoint train/val/test folds -> data/rows.parquet
python data_prep/select_parents.py                            # 30,000 / 2,499 / 5,000 parents, quotas by number of sites
python data_prep/select_parents_b.py 60000                    # 60,000 more training parents (split train_b)
python data_prep/build_trees.py SPLIT 46 [LO HI]              # exhaustive <=2-edit trees (CPU); SPLIT in train, train_b, val, test
python data_prep/precompute_states.py SPLIT 46                # featurised states
```
For the 40-fragment library copy `rows.parquet` and `parents_*.parquet` to `lib40/data/` and build the trees of `train` for parents 0-20000 (`build_trees.py train 46 0 20000`), `val`, and the states, with `KWW_FRAGSET=40`.

**2. Oracles.**
```
python oracles/pb_embed.py                                    # polyBERT fingerprints of all rows (GPU)
python oracles/pb_fit_head.py SEED                            # SEED 0, 1, 2 -> shared/polybert/heads
python oracles/pb_combine.py $R/shared/polybert/pb_oracle_3.pt 0 1 2
python oracles/train_oracle.py --lr 5e-4 --bs 512 --epochs 80 --seed 3 --out $R/shared/oracle/orc_tf_conv_e80.pt        # TF-A (partner)
python oracles/train_oracle.py --lr 5e-4 --bs 512 --epochs 80 --seed 7 --out $R/shared/oracle/orc_tf_conv2_rep.pt      # TF-B (audit)
python oracles/label_trees_pb.py SPLIT $R/shared/polybert/pb_oracle_3.pt pb [--stride i/n]    # main values of every tree node
python oracles/label_trees.py SPLIT $R/shared/oracle/orc_tf_conv_e80.pt tfa [--stride i/n]    # partner values (train, val)
python oracles/label_trees.py SPLIT $R/shared/oracle/orc_tf_conv2_rep.pt tfb [--stride i/n]   # audit values (val, test)
python data_prep/goal_scales.py                               # goal scales; copy data/scales_pb.npz to lib40/data
python oracles/mine_pairs.py && python oracles/eval_oracle_pairs.py $R/shared/polybert/pb_oracle_3.pt out.json   # fidelity on held-out edit pairs
```
Label every library and split that is used (`lib19`: train, train_b, val, test; `lib40`: train, val).

**3. Editors** (`configs/lists/train_*`). Per seed 0, 1, 2 and per library: graph editor supervised (`train_sft_graph`), two-oracle reinforcement learning (`train_rl_graph`); language editor supervised on 4 GPUs (`train_sft_qwen`, `slurm/torchrun_job.sbatch`), two-oracle reinforcement learning (`train_rl_qwen`). Checkpoints go to `<run dir>/ckpt/{graph,qwen}_{sft,rl}_s<seed>.pt` (`ckpt_6p/` for `KWW_SETTING=sixprop`, which trains on the six-property labels with the unseen request sets held out).

**4. Long chains** (`long_chain_*` lists). For round r = 1, 2, 3: `long_chain_gen_r<r>` (live rollouts on 24,000 training tasks, first successful chain kept), then `long_chain_train_r<r>` (continuation on replay of the two-edit expert + chains of rounds 1..r); `long_chain_placebo_r<r>` trains the placebo arm (replay only, same optimiser steps); `long_chain_rl` runs live reinforcement learning from round 3. Checkpoints: `<run dir>/deep/{ei,c2,rl}/`.

**5. Test set and evaluation.**
```
KWW_FRAGSET=19 python eval/freeze_tasks.py                     # shared/tasks/lt_s4000.pkl: 1,000 test parents x 4 goals
sbatch ... configs/lists/eval_editors_cap.txt                  # editors, edit caps 2, 3, n
sbatch ... configs/lists/eval_editors_long_chain.txt           # long-chain editors, placebo, cap 3
sbatch ... configs/lists/eval_editors_rounds.txt               # round-1/2 editors of the expert-iteration curve
sbatch ... --gres=gpu:0 configs/lists/eval_baselines.txt       # random, GA, BO
python eval/claude_baseline.py n --B 20                        # Claude Sonnet on 300 tasks, stage 1
python eval/claude_baseline.py n --B 40 --out DIR2 --resume_from <live dir>/claude/claude_Kn   # stage 2: budget in the prompt raised to 40
```
Results are pickles of per-task query traces under `<run dir>/live/{editors,baselines,baselines_tuned,claude}/`; the success curves and tables of the paper are computed from them by `figures/scripts/aggregate.py`. Baseline hyper-parameters: `configs/baseline_hp_k23_lib*.json` (caps 2 and 3) and `configs/baseline_hp_kn_lib*.json` (cap n); `eval/tune_baselines.py` re-selects the latter on 300 validation tasks (`run ga|bo CFG` for every configuration, then `select`). `eval/tabulated_eval.py` is the control that evaluates the same checkpoints on the tabulated two-edit trees.

**6. Shifted settings** (`KWW_FRAGSET=40`).
* Six properties: `KWW_SETTING=sixprop KWW_FRAGSET=19 KWW_REQSET=heldout python shifts/freeze_sixprop_tasks.py`, train with `KWW_SETTING=sixprop` (step 3), evaluate with `configs/lists/eval_sixprop.txt` and `KWW_SETTING=sixprop`, then `python eval/summarize_shift.py`.
* Fused rings: build the fused data domain with `KWW_SETTING=fused KWW_RUN_DIR=<root>/fused`: `preprocess_polyone.py`, `make_split_fused.py`, `select_parents_fused.py test_f 5000 3`, `build_trees.py test_f 46`; then `KWW_SETTING=fused python shifts/freeze_fused_tasks.py`, evaluate the main-line checkpoints with `configs/lists/eval_fused.txt` and summarise with `eval/summarize_shift.py`. The Claude runs of both settings are single `claude_baseline.py n --B 40` runs.

**7. Validity** (`KWW_FRAGSET=19`): `validation/prep_experimental_tg.py`, `mine_experimental_pairs.py`, `predict_experimental.py`, `rank_experimental_tg.py` (measured glass transitions of one-edit pairs, editor ranking of measured children); `validation/dft/` builds the oligomers and ORCA inputs (`confsearch.py`), parses ORCA output (`parse_orca.py`), fills gaps with PySCF (`pyscf_*.py`) and tabulates the Boltzmann-averaged gap and electron affinity (`dump_dft_table.py`). The ORCA jobs themselves (`orca/*/job.inp`) are run with the user's own scheduler.

**8. Figures and tables.** `bash figures/run_all.sh` redraws all figures and tables of the paper from `results/json` and `figures/data` (no experiment code needed); `figures/README.md` lists the scripts and how to regenerate `results/json` from raw traces.

## Notes

* Query accounting: the parent is free, a query is the first evaluation of a distinct non-parent structure; success@B is read from the first B queries of one trace (traces run to 50 queries without early stopping).
* Pickles of frozen tasks contain `kww.tasks.Goal` objects; they must be loaded with the package importable.
* Seeds fix the data streams and rollout sampling; GPU kernels are not bitwise deterministic.
* No licence has been chosen yet for the code; polyOne-derived data and weights follow polyOne's licence.
