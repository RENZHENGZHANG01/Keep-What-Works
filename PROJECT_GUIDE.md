# Keep What Works — project guide

Everything a new agent or researcher needs to understand, re-run and extend the study behind the paper *Fix One Property, Keep the Rest* (learned side-chain editor for polymer repeat units; success@B query efficiency). The paper itself is in the sibling repository `keep_what_works_paper_release` (`overleaf/`, `overleaf.zip`); the code that redraws its figures and tables is `figures/` of this repository. This file describes the **experiment repository** (this one).

State of this guide: the Qwen3-1.7B editors of the **six-property** setting have **two** training seeds; every other editor family has **three** (seeds 0, 1, 2). A third six-property Qwen seed is a planned update (Section 13.1). Numbers below are copied from the stored result summaries (`results/json/*.json`) and are exactly the numbers printed in the paper.

## Contents

0. [TL;DR](#0-tldr)
1. [Task and metrics](#1-task-and-metrics)
2. [Data and oracles](#2-data-and-oracles)
3. [Models](#3-models)
4. [Training pipeline, stage by stage](#4-training-pipeline-stage-by-stage)
5. [Evaluation protocol](#5-evaluation-protocol)
6. [Baselines](#6-baselines)
7. [Experiment-to-paper map](#7-experiment-to-paper-map)
8. [Six-property and fused-ring shifts](#8-six-property-and-fused-ring-shifts)
9. [Key results](#9-key-results)
10. [Compute and cost](#10-compute-and-cost)
11. [Pitfalls and invariants](#11-pitfalls-and-invariants)
12. [Reproduction recipe](#12-reproduction-recipe)
13. [How to extend](#13-how-to-extend)

---

## 0. TL;DR

**Problem.** Given a polymer repeat unit (the *parent*) with up to 8 editable side chains ("sites") and a library of replacement fragments (40 in the main line, the first 19 form the small-library ablation), find a structure that moves one or two requested properties into a target window while keeping the other requested properties inside their window. The only access to the properties is a *predictor* (oracle); every evaluation of a new structure costs one *query*. The metric is **success@B**: the share of tasks solved within B oracle queries.

**Method.** A learned *editor* (policy over "replace the side chain at site s by fragment f", plus STOP) is trained in three stages and then deployed *live*, with the oracle in the loop:

1. **Supervised learning (SFT)** on exhaustively labelled ≤2-edit trees (every structure reachable by one or two edits of 20,000 training parents is labelled by the main oracle; an expert distribution picks solving edits first, then edits with a solving continuation, then the best "potential").
2. **Two-oracle GRPO**: reinforcement learning whose reward and success bonus need *two* predictors to agree (main PB3 and partner TF-A); the third predictor (audit TF-B) is never trained against.
3. **Long chains by expert iteration + live GRPO**: trees beyond two edits are too large to label (N_j = C(n,j)·m^j), so the editor is run live, its own first successful chains become training data (3 rounds × 24,000 tasks, depth as an input), and a final live GRPO stage fine-tunes it in the live environment.

Two editor families share the same inputs and outputs: a 1.29 M-parameter **graph editor** and **Qwen3-1.7B + LoRA** (34.9 M LoRA + 8.5 M head parameters).

**Evaluation.** 4,000 frozen tasks (1,000 test parents × 4 goals, 1–8 sites). Each task runs to 50 queries without early stopping; success@B is read from one trace and reported up to B = 40. *Robust success* additionally requires the held-out audit oracle to confirm the change. Baselines: random edits, genetic algorithm (GA), Bayesian optimisation (BO; both tuned on validation tasks), and Claude Sonnet that sees the same feedback (300 tasks). 95 % intervals are parent-clustered bootstraps (500 resamples).

**Headline numbers** (40 fragments, up to n edits, Qwen3-1.7B editor with long-chain training + two-oracle RL): success@2/5/20/40 = 0.497 / 0.655 / 0.735 / 0.753 against Bayesian optimisation 0.109 / 0.259 / 0.582 / 0.678; robust success@5 = 0.418 vs 0.138 (3.0×). The editor needs 3 queries to solve half of the tasks, BO needs 14, GA 26. Growing the library from 19 to 40 fragments raises the editor's success@5 by +0.070 while search baselines barely move.

**Repository map.**

| path | content |
|---|---|
| `kww/` | library: chemistry and edit grammar, oracles, goals, trees, graph and Qwen policies, live environment, all path/env switches (`paths.py`) |
| `data_prep/` | polyOne → rows → splits → parents → ≤2-edit trees → featurised states → goal scales |
| `oracles/` | PB3 (polyBERT + MLP heads), TF-A/TF-B (SMILES transformers), tree labelling, oracle fidelity |
| `train/` | SFT (graph, Qwen), two-oracle RL (graph, Qwen), `long_chain/` (expert iteration, live GRPO) |
| `eval/` | frozen test tasks, live evaluation of editors, live baselines, baseline tuning, Claude baseline, tabulated control, summaries of the shifts |
| `shifts/` | freezing the six-property and fused-ring test sets |
| `validation/` | measured-Tg pairs and editor ranking test, DFT protocol for band gap / electron affinity (`validation/dft/`) |
| `configs/` | `env.sh` (environment of every run), tuned GA/BO hyper-parameters per library and edit cap (`baseline_hp_*.json`), one Slurm array list per experiment (`lists/*.txt`, one command per line) |
| `slurm/` | two Slurm templates that run a list: `array_job.sbatch` (1 GPU, 16 CPUs, 128 GB, 12 h, requeue) and `torchrun_job.sbatch` (4 GPUs, 48 CPUs, 480 GB, 48 h; Qwen SFT) |
| `figures/` | scripts, TikZ sources and plot data that redraw all 16 figures and 7 tables of the paper from `results/json` (`bash figures/run_all.sh`); Section 12.4 |
| `results/` | final numeric results of the paper: the four result summaries and the worked example (`json/`) and 35 flat tables (`csv/`): success@B, paired differences, Claude subset, shifts, audit confirmation, oracle accuracy and validity, task statistics, baseline tuning, larger edit spaces; `results/README.md` lists every file and the figure or table it feeds |
| `requirements.txt`, `README.md` | pinned packages; short repository README (this guide is the long version) |

---

## 1. Task and metrics

### 1.1 Edit space

A parent `x0` is a repeat unit with `n ≤ 8` editable side chains (sites; periodic backbone written with two `*` atoms) and a library of `m` fragments. An *edit* `a = (s, f)` replaces the **complete** singly attached side-chain component at an unused site `s` by fragment `f`. A site is edited at most once per structure; an edited structure must pass the validity and heavy-atom checks of a parent. The action set has `n_max·m + 1 = 8·40 + 1 = 321` entries (all (site, fragment) pairs and STOP).

The number of edit sets with exactly `j` edits (an upper bound on the number of distinct valid structures `j` edits away) and the size of the space within `k` edits:

```
N_j = C(n, j) · m^j          |X_{≤k}| = Σ_{j=0..k} N_j
```

For n = 4, m = 40: N1 = 160, N2 = 9,600, N3 = 256,000, N4 = 2,560,000. With the 19-fragment library an average parent has 55 distinct structures one edit away, 1,528 new structures at the second edit and 27,597 at the third (≤2 edits: 1,583; ≤3 edits: 29,180). The 40-fragment trees have ≈144 first edits and ≈21,000 two-edit trajectories per parent. Exhaustive labelling beyond two edits is out of reach; this is why the deep editors are trained by expert iteration.

Fragment library (`FRAGMENTS` in `kww/editor.py`; `*` = attachment point). First 19: methyl `*C`, ethyl `*CC`, propyl `*CCC`, isopropyl `*C(C)C`, fluoro `*F`, chloro `*Cl`, bromo `*Br`, hydroxy `*O`, methoxy `*OC`, ethoxy `*OCC`, amino `*N`, dimethylamino `*N(C)C`, cyano `*C#N`, carboxyl `*C(=O)O`, methyl ester `*C(=O)OC`, acetyl `*C(C)=O`, phenyl `*c1ccccc1`, trifluoromethyl `*C(F)(F)F`, vinyl `*C=C`. Added 21: nitro, thiol, methylthio, methylsulfonyl, amide, N-methylamide, formyl, ethynyl, allyl, tert-butyl, cyclopropyl, cyclohexyl, benzyl, tolyl, fluorophenyl, hydroxymethyl, trifluoromethoxy, phenoxy, acetoxy, acetamido, methylamino. `KWW_FRAGSET=19|40` selects the library (`N_FRAG`, `N_ACT` follow).

### 1.2 Oracles and properties

An oracle `o: X → R^P` returns property values. Ten polyOne properties exist in the label files (`PROPS` in `kww/chem.py`: Tg, Egc, Eea, Ei, Td, Tm, rho, CED, Cp, Egb). The main line uses three: **Tg** (glass transition, K), **Egc** (chain band gap, eV), **Eea** (electron affinity, eV). The six-property shift adds **Td** (decomposition temperature), **rho** (density), **CED** (cohesive energy density).

Three predictors are trained on the same polyOne labels (Section 2.3):

| role | name | used for |
|---|---|---|
| main oracle `o` | **PB3**: frozen polyBERT fingerprint + 3 averaged MLP heads | defines success; labels all training trees |
| partner oracle `o^A` | **TF-A**: SMILES transformer | enters the RL reward and RL validation |
| audit oracle `o'` | **TF-B**: SMILES transformer, different seed | evaluation only (robust success) |

### 1.3 Goals

A goal requests a set `R` of properties with windows `[l_p, u_p]`. Properties the parent violates must be **fixed** (moved into their window), the others **kept** (stay inside). Request sets of the main line: {Tg,Egc}, {Tg,Eea}, {Egc,Eea}, {Tg,Egc,Eea}; pairs fix one property, the triple fixes one or two.

Goal scale (robust spread of one-edit changes): `σ_p = 1.4826 · MAD_x( o_p(x) − o_p(x0) )` over the single-edit children of the 30,000 original training parents under the main oracle (`data_prep/goal_scales.py`): **Tg 15.567 K, Egc 0.15637 eV, Eea 0.10425 eV**. Parent mean/sd of the oracle values (inputs of the goal features): Tg 467.2/55.0, Egc 3.844/0.519, Eea 2.033/0.362.

* Keep window with parent value `f0`: `[f0 − hσκ, f0 + hσ(2−κ)]`, `κ ~ U(0.25, 1.75)`, so the window always contains the parent and has half-width `hσ`.
* Fix window of width `ωσ` whose near edge lies `δσ` from the parent, on a random side (50/50): `[f0+δσ, f0+(δ+ω)σ]` or `[f0−(δ+ω)σ, f0−δσ]`.
* **Training** draws `h, ω, δ ∈ {1,2,3}`. **All test goals** use `h = 2, ω = 2` ("medium tier"), `δ ∈ {1,2,3}`.
* A structure *solves* the task if `o_p(x) ∈ [l_p, u_p]` for all `p ∈ R` (closed intervals). Implementation: `Goal` and `sample_goal` in `kww/tasks.py`.

### 1.4 Query accounting, success@B, robust success

* The parent is free. A **query** is the first evaluation of a distinct (canonical SMILES) non-parent structure; re-proposing a known structure costs nothing and returns the stored values.
* `success@B(M) = Pr_tasks[ ∃ i ≤ B : x_i solves the task ]`, where `x_1, x_2, …` are the structures method `M` queries (adaptively, seeing all returned values).
* **Robust success.** A structure solves a task robustly if it solves it under the main oracle `o` **and** the change that the audit oracle `o'` assigns to the edit, transported to the parent value of `o`, also lies in every window:

```
õ_p(x) = o_p(x0) + o'_p(x) − o'_p(x0)  ∈  [l_p, u_p]   for all p ∈ R
```

  Implemented in `task_success` (`eval/live_common.py`): the first query index at which the main condition holds and the first at which both hold.
* **Proposition (ranking principle, paper §3 / appendix).** For any non-adaptive procedure querying B distinct structures, `Pr[success within B] ≤ min{1, Σ_{i≤B} q_(i)}` with `q_(1) ≥ q_(2) ≥ …` the sorted prior solving probabilities; uniform sampling of B distinct structures out of N candidates with N* solving ones succeeds with probability `1 − C(N−N*, B)/C(N, B)`. Adaptive procedures (the editor) are not covered; the editor replaces the flat `q` by a sharply peaked policy that is updated after every returned value.

### 1.5 Statistics

* Per-task success curves from the same trace (no early stop); editors: per-task mean over their seeds (each seed is one live run; Section 5); baselines: one run.
* 95 % intervals: **parent-clustered bootstrap**, 500 resamples of parents (all four goals of a parent move together); paired differences resample the same parents for both methods (`figures/scripts/aggregate.py`, `eval/summarize_shift.py` for the shifts).

---

## 2. Data and oracles

### 2.1 polyOne

Source: polyOne parquet shards `polyOne_aa … polyOne_ah, polyOne_hc, polyOne_hx` (list `SHARDS` in `kww/chem.py`) placed in `$KWW_DATA_ROOT/raw/polyone/`. Columns used: `smiles` and the ten property columns of `PROPS`. After canonicalisation and de-duplication: **4,702,698 rows**.

`data_prep/preprocess_polyone.py SHARD CHUNK NCHUNKS` canonicalises one chunk (one Slurm array task per (shard, chunk)) and writes labels, an *editor-domain flag* (`valid`: the repeat unit has ≥1 editable side chain under the strict ring policy and passes validity checks), `n_sites`, `nheavy` and family keys (`gcore` generic protected-core key). `data_prep/make_split.py` merges the chunks, de-duplicates by canonical SMILES and assigns **family-grouped folds** (hash of the generic core key; groups larger than 0.2 % of the editable rows are split by exact core) so that test families never appear in training: train 4,414,722 / val 138,292 / test 149,684 rows; editable-domain rows 1,250,664 / 138,292 / 149,684 (train/val/test).

Editing rules (`kww/editor.py`, `kww/chem.py`): a site is a complete side-chain component outside the *protected* atoms (the shortest backbone path between the two `*` atoms plus every ring that touches it), attached by a single bond. **Strict ring policy** (default): a parent whose backbone-touching ring is fused, spiro or bridged is rejected as ambiguous (`ambiguous_ring_system`), so it is not an editor-domain row. `RING_POLICY = "protect_system"` (fused-ring setting): the whole connected ring system is protected and the parent stays editable. Parents have ≤ 60 heavy atoms; an edited structure must pass the same validity and heavy-atom checks as a parent.

### 2.2 Parents, trees, tasks

* **Parent selection** (`data_prep/select_parents.py`, seed 20261002, no label access): stratified by site count with quotas **5 / 15 / 20 / 20 / 15 / 10 / 7.5 / 7.5 %** for 1…8 sites, ≤ 60 heavy atoms, at most 10 (train) or 3 (val, test) parents per generic core family. Plan: train 30,000 / val 2,500 / test 5,000 (val yields 2,499). `select_parents_b.py N` adds a disjoint "train_b" set (seed 777, cap 6) used only for the 19-fragment line (90,000 training parents = 30,000 + 60,000).
* **40-fragment line** uses the *prefixes* of the same parent files: first 20,000 train parents (site counts 1…8: 993/2,982/4,004/4,019/3,026/1,996/1,506/1,474) and all 2,499 val parents (125/375/500/500/375/250/187/187). Trees are built for exactly these ranges (80 train shards, 10 val shards of 250 parents). The 40-fragment test trees (first 3,000 test parents) served only a tabulated control that is not part of this repository; live evaluation needs no 40-fragment test trees because S4000 comes from the 19-fragment test parents.
* **Expert trees** (`data_prep/build_trees.py`, `kww/tree.py`): all structures reachable by one or two legal edits of a parent, with first-edit and second-edit index arrays (`t1_node`, `t2_node`, `t2_first`), written in pickled shards of 250 parents. `precompute_states.py` featurises the parent and all depth-1 child states per shard (graph arrays for the graph policy). Labels from an oracle go to `values_<tag>/<shard>.npy` (float16, all ten properties).
* **Frozen test set S4000** (`eval/freeze_tasks.py`, run **once under KWW_FRAGSET=19** because it reads the 19-fragment tabulated test trees): 1,000 of the 5,000 test parents (proportional allocation over site counts with seed 11: 50/150/200/200/150/100/75/75 parents for 1…8 sites, mean 4.2 sites) × 4 goals (goal RNG seed 2026, medium tier) = **4,000 tasks** (200/600/800/800/600/400/300/300 tasks per site count), stored with the parents' main- and audit-oracle values in `shared/tasks/lt_s4000.pkl`. Both libraries and all methods evaluate exactly these tasks, so the 19 vs 40 comparison is paired.
* **S300** (Claude): 300 tasks drawn uniformly (`default_rng(7)`) from S4000 (`eval/claude_baseline.py`).

### 2.3 The three oracles

**PB3, main oracle** (`oracles/pb_embed.py`, `pb_fit_head.py`, `pb_combine.py`; `kww/oracle.py`, `kww/pbcommon.py`). Frozen polyBERT (12-layer DeBERTa, 600-d mean-pooled fingerprint, strings fed in `[*]` form, ≤ 512 tokens). Fingerprints of all rows are precomputed once (`shared/polybert/emb_rows_f16.npy`, fp16). Head: standardised input → MLP 600-2048-2048-2048-10 (GELU; ten properties; loss weight 3 on Tg/Egc/Eea; Huber δ = 0.2); AdamW lr 1e-3, wd 0.01, betas (0.9, 0.99), batch 4,096, 250,000 steps, 1,000-step warm-up, cosine to 2 %, EMA, best EMA checkpoint on a 60,000-row validation sample; three seeds (0, 1, 2) averaged into `pb_oracle_3.pt`. Validation MAE per head (Tg K / Egc eV / Eea eV): 2.46/0.0167/0.0123, 2.47/0.0166/0.0124, 2.49/0.0167/0.0123.

**TF-A (partner) and TF-B (audit)** (`oracles/train_oracle.py`). SMILES transformer: d = 512, 10 layers, 8 heads, pre-norm, CLS + mean-pool head, max length 256, ten properties; 80 epochs, lr 5e-4, batch 512, wd 0.01, random-SMILES augmentation p = 0.5, best epoch on 60,000 validation rows (overfits after ≈ 50 epochs). TF-A: `--seed 3` → `shared/oracle/orc_tf_conv_e80.pt`; TF-B: `--seed 7` → `shared/oracle/orc_tf_conv2_rep.pt`. The script is resumable.

**Fidelity** (held-out test fold, family-disjoint, 14,597 in-table (parent, child) one-edit pairs; `oracles/mine_pairs.py` + `oracles/eval_oracle_pairs.py`):

| | static MAE Tg K / Egc eV / Eea eV | edit-delta MAE | Tg delta R² |
|---|---|---|---|
| PB3 | 2.33 / 0.0139 / 0.0104 | 3.98 / 0.0227 / 0.0201 | 0.993 |
| TF-A | 4.08 / 0.0324 / 0.0258 | 7.57 / 0.0505 / 0.0458 | 0.974 |
| TF-B | 4.11 / 0.0322 / 0.0258 | 6.60 / 0.0542 / 0.0448 | 0.980 |
| zero-change baseline | — | 51.3 / 0.478 / 0.322 | — |

Sign accuracy of the PB3 change for true changes <1σ / 1–3σ / >3σ (robust unit Tg 11.9 K, Egc 0.113, Eea 0.084): Tg .857/.999/1.0, Egc .920/.999/1.0, Eea .918/1.0/1.0.

**Labelled trees** (`oracles/label_trees_pb.py SPLIT CKPT TAG`, `oracles/label_trees.py SPLIT CKPT TAG [--stride i/n]`): main-line label sets are `values_pb` (main oracle: train, val, test), `values_tfa` (partner oracle in RL: train, val) and `values_tfb` (audit oracle, used for the parents of the frozen test tasks: val, test of `lib19`). Finished shards are skipped, so strided arrays are restartable.

### 2.4 Validation of the oracle against measurements (not part of training)

See Section 5.5 and `validation/`.

---

## 3. Models

Both editors compute `π_θ(a | x_t, g, v_t, t)` over the 321 actions; illegal actions are masked; `π = softmax` over legal actions. Inputs: current structure `x_t`, goal `g`, oracle values `v_t` observed for `x_t` (feedback), step `t`, and (deep editors) the chain depth.

### 3.1 Goal feature vector (`GOAL_DIM = 25`, `kww/policy.py`)

For each of the up to 3 properties (7 numbers each): requested flag; `(lo − v)/σ` and `(v − hi)/σ` of the **current** value, clipped to ±10; in-window flag; `(lo − f0)/(3σ)` and `(hi − f0)/(3σ)` relative to the **parent** value (clip ±30, ÷3); standardised parent value `(f0 − μ)/sd`. Then: step flags (index 21 = first step, 22 = later steps), feedback-seen flag (23) and chain depth `(depth − 1)/6` for depth ≥ 2 (index 24, deep editors only, 0 otherwise). In the six-property setting the vectors cover six properties (`NP = 6`).

### 3.2 Graph editor (`kww/policy.py`; 1.285 M parameters)

* Atom state = sum of 7 categorical embeddings (d = 192): element (17 classes), degree (8), formal charge (5), hydrogen count (6), hybridisation (5), aromatic/ring flag (4), **editor role** (5: backbone/protected; anchor atom of an editable site; side-chain atom of an editable site; the two roles of an already edited site). Edges: 9 types (4 bond types × ring/non-ring + the periodic closure between the two `*` atoms).
* 5 residual message-passing layers: `h ← h + MLP(LN((1+ε_ℓ)h + Σ_j ReLU(h_j + e_ij)))`, MLP = Linear(d,2d)–GELU–Linear(2d,d), learnable ε per layer.
* Readout: sum/30 and mean pooling → Linear+GELU → graph vector; goal vector → MLP; `context z` = LN(MLP([graph vector, goal])).
* Site embedding `u_s = MLP([anchor-atom state, mean state of side-chain atoms, z])` for the 8 site slots.
* **Pointer head:** `ℓ(s,f) = kᵀ GELU(W_a u_s + W_b E_f + W_z z)` with learned fragment embeddings `E_f` (40 × d); STOP logit = MLP(z).
* **Auxiliary head** Linear(d,3) on the same hidden state predicts the change of each property (in σ units) of every (site, fragment) child; smooth-L1, weight 0.5 (SFT only).

### 3.3 Language editor (`kww/qwenpolicy.py`)

* Backbone Qwen3-1.7B (bf16, frozen) with **LoRA** r = 32, α = 64 (= 2r), dropout 0, targets `q,k,v,o,gate,up,down` in all 28 layers (34.9 M LoRA parameters) + heads (8.5 M): site head Linear(2048, 9) → `a_s` (+ STOP); fragment head MLP([h, site embedding]) 4096→2048→40 → `b_{s,f}`. Logit `ℓ(s,f) = a_s + b_{s,f}`. Max 640 tokens, right padding, last prompt token's hidden state, gradient checkpointing. Local weights are required (`KWW_QWEN_DIR`).
* **Prompt** (`build_text`): `Polymer repeat unit edit, step {k} of at most 2. Editable side chains are tagged with atom-map numbers.` (deep editors at depth ≥ 2: `step {depth+1} of an open-ended chain.`); one line per requested property `{Tg|Egc|Eea}: target {lo} to {hi}, now {v} (ok|violated), parent level {z}` (all numbers in goal scales: window relative to the parent, current value relative to the parent, standardised parent level; clipped ±30, one decimal; before feedback `now unknown`); then `SMILES: <canonical SMILES>` in which the root atom of every still-editable side chain carries its slot number 1…8 as atom-map number; then `Action:`.

### 3.4 Editor families (checkpoint names; `families()` in `kww/paths.py`)

| family key | stage | checkpoint (`<run>` = `$KWW_DATA_ROOT/lib40`) |
|---|---|---|
| `graph_sft`, `qwen_sft` | SFT on ≤2-edit trees | `<run>/ckpt/{graph,qwen}_sft_s{0,1,2}.pt` |
| `graph_rl`, `qwen_rl` | SFT + two-oracle RL | `<run>/ckpt/{graph,qwen}_rl_s{0,1,2}.pt` |
| `graph_dsft`, `qwen_dsft` | + long-chain training (expert iteration, 3 rounds) | `<run>/deep/ei/{graph,qwen}_s{s}_r3.pt` |
| `graph_drl`, `qwen_drl` | + live GRPO from round 3 (**final editors of the paper**) | `<run>/deep/rl/{graph,qwen}_s{s}.pt` |
| `graph_c2`, `qwen_c2` | placebo for expert iteration | `<run>/deep/c2/{graph,qwen}_s{s}_r3.pt` |
| `*_dsft_r1`, `*_dsft_r2` | rounds 1 and 2, seed 0 only (iteration plot) | `<run>/deep/ei/{graph,qwen}_s0_r{1,2}.pt` |

In the paper tables "SFT", "+ long-chain training", "+ two-oracle RL" are `*_sft`, `*_dsft`, `*_drl`; the arm `*_rl` (RL directly on the SFT editor) appears in the edit-cap table and the robustness figure. Seed s of each stage starts from seed s of the previous stage.

---

## 4. Training pipeline, stage by stage

Conventions: `source configs/env.sh` after setting `KWW_DATA_ROOT` (main line: `KWW_FRAGSET=40`, `KWW_SETTING=main`). Unless a library is named, data-preparation steps that are library independent run once under `KWW_FRAGSET=19`. Environment: Python 3.10 and the pinned `requirements.txt` (Section 12.1). Every experiment has a **list file** in `configs/lists/` (one command per line, paths relative to the repository root) that is run as a Slurm array: `sbatch --array=0-$(( $(wc -l < configs/lists/LIST.txt) - 1 )) slurm/array_job.sbatch configs/lists/LIST.txt` (CPU-only lists add `--gres=gpu:0 --mem=64G`; the Qwen SFT list uses `slurm/torchrun_job.sbatch`, whose lines hold only the script arguments). The commands in this section are what those list lines execute. GPU = one H100/H200-class device unless noted. Runtimes below are from the Slurm accounting of the original runs (elapsed × allocated devices); "unknown" where not recorded.

### 4.0 Directory layout under `$KWW_DATA_ROOT` (`kww/paths.py`)

```
raw/polyone/                 polyOne parquet shards (input)
shared/oracle/               orc_tf_conv_e80.pt (TF-A), orc_tf_conv2_rep.pt (TF-B)
shared/polybert/             emb_rows_f16.npy, heads/head_s{0,1,2}.pt, pb_oracle_3.pt
shared/models/               polyBERT/, Qwen3-1.7B/   (or KWW_POLYBERT_WEIGHTS, KWW_QWEN_DIR)
shared/tasks/lt_s4000.pkl    frozen 4,000 test tasks
lib19/  lib40/  fused/       run directories:
   data/{rows,parents_*}.parquet, pre/, trees/, states/, values_{pb,tfa,tfb}/, scales_pb.npz, table_pairs_full.parquet
   ckpt/ (and ckpt_6p/)      SFT and RL checkpoints
   deep/{ei,c2,rl}/          expert iteration, placebo, live GRPO
   live/ (live_6p/, live_fused/)   editors/, baselines/, baselines_tuned/, tune/, claude/, tab/, summary.json
ext/                         measured-Tg and DFT validation inputs/outputs
```

Environment switches (all read in `kww/paths.py` unless noted): `KWW_DATA_ROOT` (default `./kww_data`), `KWW_FRAGSET` (19 | 40, default 40), `KWW_SETTING` (main | sixprop | fused), `KWW_REQSET` (train | heldout | all | orig; six-property goal sampling), `KWW_RUN_DIR` (override of the run directory; used for the fused-ring data domain), `KWW_POLYBERT_WEIGHTS`, `KWW_QWEN_DIR`, `KWW_HP_JSON` (baseline hyper-parameter file, `eval/run_baselines_live.py`), `KWW_XTB` (xTB executable, `validation/dft/oligomer.py`), and for the Slurm templates `KWW_PYTHON` (interpreter of array jobs, default `python`) and `KWW_TORCHRUN` (default `torchrun`).

### Stage S0 — data preparation (CPU; library independent, run under `KWW_FRAGSET=19`)

```bash
# 1. canonicalise polyOne: 10 shards x NCHUNKS chunks (Slurm array); output data/pre/sXX_cYY.parquet
python data_prep/preprocess_polyone.py SHARD CHUNK NCHUNKS
# 2. merge, de-duplicate, family-grouped folds -> data/rows.parquet
python data_prep/make_split.py
# 3. parents (stratified by sites; seeds fixed) -> data/parents_{train,val,test}.parquet
python data_prep/select_parents.py
python data_prep/select_parents_b.py 60000        # only for the 19-fragment line (train_b)
# 4. exhaustive <=2-edit trees, 250 parents per shard, multiprocessing  -> data/trees/{split}_{lo:06d}.pkl
python data_prep/build_trees.py SPLIT NPROC [LO HI]      # SPLIT in train | val | test | train_b
# 5. featurised parent + depth-1 states per shard -> data/states/
python data_prep/precompute_states.py SPLIT NPROC
```

For the **40-fragment line** (`KWW_FRAGSET=40`, run directory `lib40`): copy `data/rows.parquet` and `parents_*.parquet` from `lib19/data` (and, after S1, `scales_pb.npz`); trees are built only for the prefixes `build_trees.py train NPROC 0 20000` and `val NPROC` (all 2,499 val parents); then `precompute_states.py train` and `val`. Cost: ≈150 CPU-hours for the 40-fragment trees (Slurm accounting); the 19-fragment trees (90,000 train parents) were built on a local 96-core machine, time unknown.

### Stage S1 — oracles (GPU)

```bash
# main oracle PB3
python oracles/pb_embed.py                                  # fingerprints of all rows (0.3 GPU-h)
for S in 0 1 2; do python oracles/pb_fit_head.py $S 250000; done       # 3 heads, ~0.15 GPU-h each
python oracles/pb_combine.py $KWW_DATA_ROOT/shared/polybert/pb_oracle_3.pt 0 1 2
# partner (TF-A) and audit (TF-B) transformers
python oracles/train_oracle.py --out $KWW_DATA_ROOT/shared/oracle/orc_tf_conv_e80.pt  --epochs 80 --seed 3 --lr 5e-4 --bs 512
python oracles/train_oracle.py --out $KWW_DATA_ROOT/shared/oracle/orc_tf_conv2_rep.pt --epochs 80 --seed 7 --lr 5e-4 --bs 512
# label the tabulated trees (all ten properties) -> data/values_<tag>/
python oracles/label_trees_pb.py SPLIT $KWW_DATA_ROOT/shared/polybert/pb_oracle_3.pt pb     # lib19: train, train_b, val, test; lib40: train, val
python oracles/label_trees.py   SPLIT .../orc_tf_conv_e80.pt  tfa                             # partner values: train, val (every library used)
python oracles/label_trees.py   SPLIT .../orc_tf_conv2_rep.pt tfb                             # audit values: lib19 val, test (frozen test tasks)
# goal scales (19-fragment trees, after labelling values_pb) -> data/scales_pb.npz ; copy to lib40/data
python data_prep/goal_scales.py
# oracle fidelity (optional): in-table one-edit pairs of the val/test folds, then per-oracle MAE
python oracles/mine_pairs.py [NPROC] ; python oracles/eval_oracle_pairs.py CKPT [OUT] [DEVICE] [PAIRS]
```

Runtime: TF-A ≈ 77 GPU-h and TF-B ≈ 98 GPU-h (Slurm accounting including resumed segments; single jobs of 28–35 h); PB3 heads < 1 GPU-h in total; labelling the 40-fragment trees ≈ 2 GPU-h per oracle; labelling the 19-fragment trees ≈ 3 GPU-h per oracle and split group.

### Stage S2 — frozen tasks

```bash
KWW_FRAGSET=19 python eval/freeze_tasks.py      # -> shared/tasks/lt_s4000.pkl (asserts it does not exist yet)
```

### Stage S3 — supervised learning on labelled trees (SFT)

**Expert distribution** (`kww/policy.py`, `kww/tasks.py`). For goal `g` and tree state `x`: `A1(x)` = actions whose child solves the task; `A2(x)` = actions that have a solving continuation within the remaining edits (first step only); potential `φ(v) = −max_{p∈R} d_p(v) − η·mean_{p∈R} d_p(v)` with `d_p(v) = min(dist(v_p, [l_p,u_p])/σ_p, D)`, `η = 0.25`, `D = 10`. Expert `e*` = uniform over `A1` if non-empty, else uniform over `A2`, else uniform over `argmax_a φ(v(x ⊕ a))`; at the second step the expert also holds the STOP mass; goals with no solution get weight 0.5. Loss: `L_SFT = −E Σ_a e*(a|x) log π(a|x,g) + 0.5·L_aux` (aux = graph editor only).

**Samples per parent and epoch:** 6 sampled goals; for each goal the step-1 expert distribution plus two step-2 states (one reached by the expert's action, one by a uniform first action) with the expert including STOP. Goals for training are sampled with the training request sets (Section 1.3).

| | graph editor (`train/train_sft.py`) | Qwen3-1.7B editor (`train/train_sft_qwen.py`) |
|---|---|---|
| optimiser | AdamW lr 1e-3, wd 0.01, 300-step warm-up + cosine, clip 1.0, bf16 autocast | AdamW wd 0; LoRA lr 2e-4, heads lr 1e-3; 150-step warm-up + cosine, clip 1.0 |
| batch | 28 parents/batch (512 // (6 goals × 3 states)) | 6 parents × 4 GPUs × ≈18 samples = 432 samples/step |
| length | **54 epochs** on 20,000 parents (40 fragments; 12 epochs on 90,000 parents for 19 fragments — the same ≈19 M sample budget) | **44,000 steps** (≈19 M samples) |
| checkpoint selection | best validation success@10 after every epoch (1,500 val tasks, 24 rollouts) | best validation success@10 every 4,000 steps (600 val tasks, 12 rollouts) |
| seeds | 0, 1, 2 | 0, 1, 2 |
| command | `python train/train_sft.py --seed S` | `torchrun --standalone --nproc_per_node=4 train/train_sft_qwen.py --seed S` |
| output | `<run>/ckpt/graph_sft_s{S}.pt` | `<run>/ckpt/qwen_sft_s{S}.pt` |
| cost | ≈ 0.4 GPU-h per seed | ≈ 96 GPU-h per seed (4 GPUs × ≈ 24 h) |

Defaults of `--epochs` follow `KWW_FRAGSET` (12 for 19, 54 for 40). Library-19 SFT uses `--pattern "*"` (all 90,000 parents, shards `0*` and `b*`).

### Stage S4 — two-oracle GRPO on the tabulated trees ("RL" arms)

Starts from `*_sft_s{S}.pt`, writes `*_rl_s{S}.pt`.

Reward of a rollout `τ = (a_1,…,a_T)` (`train/train_rl.py`):

```
r(τ) = Σ_t [ φ(v_t) − φ(v_{t−1}) − c − μ ρ_t ] + β·1[solved]
     = φ(v_T) − φ(v_0) − cT − μ Σ_t ρ_t + β·1[solved]            (the potential terms telescope)
ρ_t  = Σ_{p satisfied at t−1} d_p(v_t)         (distance of properties pushed out of their window)
c = 0.05 (edit cost),  μ = 1 (protection penalty),  β = 5 (success bonus)
```

Distances in `φ`, `ρ_t` and the success test use the **larger of the main-oracle distance and the distance under the partner oracle TF-A transported to the main parent value** (`õ` of Section 1.4 with `o^A`), so a goal counts as met only if both oracles agree. TF-B never enters training. Group-relative advantage `Â_i = (r_i − r̄)/(σ̂_r + 1e-4)` shared by all steps of rollout `i`; one on-policy update per iteration; loss `L_RL = −E[Â_i Σ_t log π(a_{i,t})] + β_KL·KL(π‖π_SFT) − β_H·H(π)` with `β_KL = β_H = 0.02`.

| | graph (`train/train_rl.py --seed S`) | Qwen (`train/train_rl_qwen.py --seed S`) |
|---|---|---|
| iterations | 2,000 | 800 |
| tasks × rollouts (G) | 48 × 16 | 32 × 8 |
| lr | 3e-5 (AdamW, wd 0) | LoRA 1e-5, heads 1e-4 |
| tasks | from the 20,000 train parents (`--pattern 0*`); kept if a ≤2-edit solution exists, else with probability 0.1 (`--reach_frac 0.9`) | same sampler |
| rollouts | temperature 1, clip 1.0 | same |
| selection | validation **robust** success (main AND transported partner), mean of success@{1,5,20}; graph every 250 its on 1,500 val tasks, Qwen every 100 its on 600; iteration-0 SFT kept unless beaten | |
| cost | ≈ 0.3 GPU-h per seed | ≈ 2.9 GPU-h per seed |

### Stage S5 — long chains by expert iteration (`train/long_chain/`)

Rounds r = 1, 2, 3 per (family, seed):

```bash
# data: run the current editor LIVE on 24,000 fresh train tasks (sampled with replacement from train parents with >= 3 sites)
python train/long_chain/gen_chains.py FAMILY SEED ROUND [--shard i --nshards n]    # B=30 queries, <=300 iterations/task
#   round 1 uses ckpt/{family}_sft_s{SEED}.pt, round r>1 uses deep/ei/{family}_s{SEED}_r{r-1}.pt
#   writes deep/ei/chains_{family}_s{SEED}_r{ROUND}_sh{i}of{n}.pkl   (graph: 2 shards, Qwen: 4 shards in the original runs)
# training round: continue from the previous editor on replay + lambda x chain steps of rounds 1..r
python train/long_chain/train_ei.py FAMILY SEED ROUND [--arm ei|c2] [--steps N]
#   writes deep/ei/{family}_s{SEED}_r{ROUND}.pt   (arm c2: deep/c2/..., placebo)
```

* **Data rule.** First rollout greedy, then sampled (T = 1), "latest" continuation; success = **main oracle only**; the **first** successful chain of every task is kept; each of its steps plus a final STOP becomes a supervised example with the chain depth as input (goal feature 24 and the prompt text above).
* **Training rule.** `L_EI = L_SFT + λ·E_{(x,a,g)∼D_r}[−log π(a|x,g)]`, λ = 1, `D_r` = chain steps of rounds 1…r; the replay term is the original two-edit SFT loss (same dataset code, 6 goals per parent, aux 0.5 for graph) so the editor cannot forget the tree.
* Graph: **1,500 steps**, lr 3e-4, wd 0.01, 50-step warm-up + cosine, 28 replay parents + 256 chain steps per step. Qwen: **800 steps**, LoRA lr 5e-5, heads 3e-4, 6 replay parents + 64 chain steps per step.
* **Placebo `--arm c2`:** identical steps, lr and schedule, replay loss only, no depth input — separates "more optimiser steps" from "chain data".
* Cost per 3 seeds × 2 families (Slurm accounting): chain generation ≈ 10 GPU-h per round, training ≈ 1.5 GPU-h per round, placebo ≈ 3 GPU-h.

### Stage S6 — live GRPO (arm `drl`; the final editors)

```bash
python train/long_chain/rl_live.py FAMILY SEED [--init PATH] [--iters N] [--out PATH]     # start: deep/ei/{family}_s{SEED}_r3.pt  ->  deep/rl/{family}_s{SEED}.pt
```

Same reward as S4 (`c = 0.05`, `μ = 1`, `β = 5`, KL 0.02, entropy 0.02, main + transported TF-A), but rollouts run in the **live environment**: chains of any length up to n, STOP allowed from depth 1, temperature 1, no restarts; the advantage of a chain applies to all its steps. Tasks: 25 % from parents with < 3 sites; a task is kept if a ≤2-edit solution exists, else with probability 0.5 (`--reach_frac 0.5`). Graph: 1,000 iterations × 48 tasks × G = 16, lr 3e-5; Qwen: 400 iterations × 32 × G = 8, LoRA lr 1e-5, heads 1e-4 (defaults selected by family inside the script). Validation: 500 val tasks, live robust success@{1,2,5,10,20} (B = 20) with the partner oracle TF-A transported, evaluated every 250 (graph) / 100 (Qwen) iterations; best by mean success@{1,5,20}. Cost ≈ 2.4 GPU-h per graph-or-Qwen seed on average (14.4 GPU-h for 3 seeds × 2 families).

### Stage S7 — evaluation of editors and baselines

See Sections 5 and 6 (commands there).

### Stage S8 — shifts

See Section 8.

### Stage S9 — validation of the oracle on measurements

See Section 5.5.

---

## 5. Evaluation protocol

### 5.1 The live environment (`kww/live.py`, `eval/run_editor_live.py`)

* **Tasks:** the frozen S4000 (Section 2.2), identical for all methods, libraries and seeds.
* **Budget:** every task runs to `B_max = 50` queries **without early stopping** (editors never see success flags; main and robust success come from one trace); success@B is read from the trace and reported up to B = 40.
* **Rollouts:** a rollout starts at the parent; the first rollout of a task is greedy (argmax), later rollouts sample from the policy at temperature 1 (Gumbel top-k order over legal actions). The editor proposes an edit, the new structure is queried (one query if new), the editor reads the returned values and continues from the new structure, stops, or reaches a dead end; the next rollout restarts from the parent. Per-task step cap 400 (`--iter_max`).
* **Legality by rejection:** candidate actions are tried in blocks of 4 in policy order (`--cand_block`) until one yields a chemically valid structure that differs from its parent, so illegal actions cost **no** query. STOP is allowed from depth 1.
* **Chain end:** STOP, no legal action, `K` edits reached (K ∈ {2, 3, n_sites}), or a *terminal node* (a valid graft that fails the full validation or the heavy-atom cap: it can be queried but not extended).
* **Query accounting:** parent free; a query is the first evaluation of a distinct canonical non-parent structure.
* **Oracles in evaluation:** main PB3 and audit TF-B (CPU/GPU `OracleCPU`); robust success as in Section 1.4. The partner TF-A is never used in evaluation.
* **Seeds:** the three training seeds *are* the three evaluation runs: checkpoint seed `s` is run once with RNG `default_rng((s+1)·1,000,003 + task index)`; the per-task success of a family is the mean over its seeds. Baselines run once (seed 0).
* **Equivalence check:** with the edit cap set to K = 2 the live environment reproduces the tabulated two-edit evaluation of the same checkpoints within 0.015 success (`eval/tabulated_eval.py`, run under `KWW_FRAGSET=19`).

```bash
# one live run = one (family, seed, K): 4,000 tasks, chunks of 128 on one GPU, CPU workers (--workers 14)
python eval/run_editor_live.py FAMILY SEED K [--B 50] [--limit N] [--chunk 128] [--workers 14] [--out DIR]
#   FAMILY in {graph,qwen}_{sft,rl,dsft,drl,c2} ; K in 2 | 3 | n
#   -> <run>/live/editors/{FAMILY}_s{SEED}_K{K}_latest.pkl   (skipped if it already exists)
python eval/tabulated_eval.py FAMILY SEED [--limit N]        # control, under KWW_FRAGSET=19 (<live>/tab/)
```

### 5.2 Run matrix of the paper

| paper item | families | seeds | K | library | script |
|---|---|---|---|---|---|
| Table 1, Fig. 4 (efficiency), Fig. 5 (library), Fig. 6 (chains), robustness, tables by sites/goals | `{graph,qwen}_{sft,rl,dsft,drl}` | 0,1,2 | n | 40 and 19 | `lists/eval_editors_cap.txt` (sft, rl), `lists/eval_editors_long_chain.txt` (dsft, drl) |
| edit-cap table (appendix) | `{graph,qwen}_{sft,rl}` (+ `graph_{dsft,drl}`) | 0,1,2 | 2, 3, n (deep graph editors: 3, n) | 40 | same lists |
| chain-aware training vs placebo | `{graph,qwen}_c2` | 0,1,2 | n | 40 | `lists/eval_editors_long_chain.txt` |
| expert-iteration rounds plot | `{graph,qwen}_dsft_r1`, `_dsft_r2` (round 0 = `_sft`, round 3 = `_dsft`) | 0 | n | 40 | `lists/eval_editors_rounds.txt` |
| random, GA, BO | — | one run | 2, 3, n | 40 and 19 | `lists/eval_baselines.txt` (random 2/3/n, GA and BO 2/3 with default hp, GA and BO n tuned) |
| Claude Sonnet | — | S300, one run | n | 40 | `claude_baseline.py` |
| six-property shift | `{graph,qwen}_{sft,rl}` of `ckpt_6p` | 0,1,2 (Qwen: 0,1 until the third seed) | n, `--B 40` | 40 | `lists/eval_sixprop.txt` with `KWW_SETTING=sixprop` (also holds random/GA/BO with `--B 40`) |
| fused-ring shift | the main-line families (`graph/qwen_{sft,rl,dsft,drl}`) | 0,1,2 | n | 40 | `lists/eval_fused.txt` with `KWW_SETTING=fused` (also holds random/GA/BO) |

The 19-fragment ablation repeats S3–S6 with `KWW_FRAGSET=19` (SFT on 90,000 parents for 12 epochs, same sample budget) and is evaluated on the same S4000 tasks.

### 5.3 Aggregation

* **Main line:** `figures/scripts/aggregate.py` reads the raw traces of the live runs and writes `results/json/results.json` (success curves B = 1…50, main and robust, paired differences, depth shares, Claude subset); `figures/scripts/extra_analysis.py` writes `results/json/extra.json` (by number of sites and request set, queries to reach a success level, expert-iteration rounds). Both import this repository's package and read the raw traces from the data root (`KWW_DATA_ROOT`); the stored `results/json/*.json` are the inputs of the figures and tables (`figures/run_all.sh`).
* **Shifts:** `eval/summarize_shift.py` (`KWW_SETTING=sixprop|fused KWW_FRAGSET=40`, six-property additionally `KWW_REQSET=heldout`) → `<live dir>/summary.json`: success@B and robust success@B per arm with 95 % bootstrap intervals, paired differences, and Claude on its 300 tasks next to all other arms on the same 300 tasks. This JSON is the input of `fig_transfer`.
* Per-task numbers: `task_success` returns the 1-based query index of the first main and first robust success; `success_curve` turns indices into success@B.

* **Stored results:** `results/json/` holds the four summaries (`results.json`, `extra.json`, `sixprop40_summary.json`, `fused40_summary.json`) that every number of the paper comes from, and `results/csv/` the same numbers as flat tables (B = 1…40); `results/README.md` documents the files.

### 5.4 Intervals and comparisons

Parent-clustered bootstrap (500 resamples, seed 0) of the mean per-task success; differences between two methods are paired on tasks. "Editor" in the text = Qwen3-1.7B, long-chain training + two-oracle RL (`qwen_drl`), live with up to n edits. Claude is compared with the other arms on the same 300 tasks only.

### 5.5 Validation of the oracle on measurements (`validation/`)

Success is defined by a predictor, so its edit-level changes are checked against measured and quantum-chemical changes of one-edit pairs. All validation scripts run under `KWW_FRAGSET=19` (the pairs are defined by the 19-fragment grammar, strict ring policy).

**(a) Measured glass transitions** — PolyInfo experimental Tg (ADEPT release `TG_EXP.csv`, 7,208 polymers; placed at `$KWW_DATA_ROOT/ext/TG_EXP.csv`):

```bash
python validation/prep_experimental_tg.py [NPROC]        # canonicalise -> ext/tgexp_canon.parquet
python validation/mine_experimental_pairs.py [NPROC]     # one-edit pairs, both with measured Tg -> ext/pairs_tgexp_strict_d1.parquet
python validation/predict_experimental.py                # PB3, TF-A, TF-B predictions -> ext/pred_tgexp.npz  (GPU)
python validation/rank_experimental_tg.py [NPROC]        # retrospective editor test (GPU; needs the 19-fragment editors) -> ext/rank_exp_tg_tasks.pkl, ext/results_editor_rank.md
```

Results (paper, Fig. validity): on **14,167** pairs with measured Tg the predicted change correlates with the measured one at **r = 0.82** and has the measured sign in **82 %** of pairs (57 % for the smallest predicted changes, 97 % beyond four goal scales). Absolute agreement on all 7,204 usable polymers: MAE 29.2 K, Pearson 0.930 (PB3). Editor ranking test: among the measured children of a parent, the child that the language editor ranks first moves Tg the right way in **64 %** of tasks, against 44 % for a random child and 58 % when the oracle ranks all children.

**(b) Quantum-chemical band gap and electron affinity** (`validation/dft/`): 1,267 polymers (parents with ≤ 30 heavy atoms and ≥ 2 measured one-edit children, plus their children; 8 ionic polymers excluded). Protocol per molecule (`confsearch.py`): capped dimer (`oligomer.py`) → ETKDGv3, 500 conformers → MMFF94 optimisation → GFN2-xTB single points on unique MMFF minima → GFN2-xTB optimisation (`--opt normal`) of the 50 lowest by xTB energy plus the 15 lowest by MMFF → unique xTB minima → ORCA jobs for the ≤ 4 lowest minima within 3 kcal/mol (PBE0-D3BJ/def2-SVPD; neutral singlet and vertical anion doublet at the same geometry; `parse_orca.py`). Molecules without a usable ORCA result fall back to PySCF (`pyscf_plan.py`, `pyscf_gapea.py`; PBE0/def2-SVPD with density fitting, D3 omitted because it cancels in the vertical EA; mean EA offset to ORCA removed via `pyscf_compare.py`). Per-molecule Boltzmann-weighted gap/EA over the ≤ 4 minima: `dump_dft_table.py ROOT` → `dft_table.json`. 351 of the 1,267 molecules (28 %) are flagged conformation-sensitive (gap range > 0.3 eV) and are excluded for the gap. The molecule selection (`selection.json`, `smiles.txt`) and the pair-level analysis are recorded in `figures/scripts/export_validity.py`; the selection script itself is not part of this repository (**unknown** location).

Results: Egc vs DFT gap — 6,289 pairs, Pearson 0.83, sign agreement 0.88 (0.91 when the oracle change is ≥ 1 goal scale); Eea vs DFT EA — 12,056 pairs, Pearson 0.70, sign agreement 0.80 (0.86 for changes ≥ 1 scale). Not a claim about absolute DFT values: slopes are 1.29 and 1.55 eV per oracle eV.

---

## 6. Baselines

All baselines query through the same environment and see the same budgets and edit caps as the editors (`eval/run_baselines_live.py`; trace format `{edits, pb, tfb, node}`; oracle on CPU).

* **Random:** draws the chain length `j` with weight `C(n,j)·m^j`, then sites uniformly without replacement and fragments uniformly (uniform over legal edit sets with ≤ K edits).
* **Genetic algorithm (GA):** genome = edit set; population `P = 3`; initial genomes have one or two edits (`p_two = 0.5`); tournament of 2 on the potential `φ`; no crossover (`p_cx = 0`); mutation probability `p_mut = 0.5` (45 % change a fragment, 25 % move an edit to another free site, 30 % add or drop an edit; add only below K); duplicate structures are never queried; population truncated to the best 3 by potential; fallback = random unseen structure.
* **Bayesian optimisation (BO):** independent Gaussian process per requested property on the change in σ units; features of an edit set = one-hot (site, fragment) vector + fragment-count vector `c`; kernel `w1·exp(−d_H/ℓ1) + w2·exp(−‖c−c'‖²/ℓ2)` (`d_H` Hamming distance between the (site, fragment) sets); acquisition = posterior probability that all requested properties lie in their windows (posterior N(μ, sf2·var)); `n0 = 2` random initial queries; candidate pool = 2,000 random edit sets + 100 mutations of each of the 3 best queried; observation noise 0.01; the top-40 candidates are tried until a legal new structure is found.
* **Claude Sonnet with feedback** (`eval/claude_baseline.py`, Section 6.3).

### 6.1 Hyper-parameters (`configs/`)

| file | use | GA | BO |
|---|---|---|---|
| `baseline_hp_k23_lib19.json` | K = 2, 3, 19 fragments (tuned on 2-edit tables) | P 3, p_two 0.5, p_cx 0, p_mut 0.5 | w1 1, w2 10, l1 8, l2 16, sf2 0.25, noise 0.01, n0 2 |
| `baseline_hp_k23_lib40.json` | K = 2, 3, 40 fragments | same GA | w1 1, w2 3, l1 8, l2 64, sf2 1.0, noise 0.01, n0 2 |
| `baseline_hp_kn_lib19.json` | **K = n, 19 fragments (retuned in the live setting)** | same GA | w1 1, w2 10, l1 8, **l2 64**, sf2 0.25, noise 0.01, n0 2 |
| `baseline_hp_kn_lib40.json` | **K = n, 40 fragments (retuned in the live setting)** | same GA | w1 1, w2 3, l1 8, l2 64, **sf2 0.25**, noise 0.01, n0 2 |

The genetic algorithm keeps the same configuration (population 3, mutation 0.5) after tuning in both libraries; BO changed (bold). The paper reports the K = n baselines with the `kn` files (arms `gat`, `bot`, stored in `live/baselines_tuned/`), and the K = 2, 3 baselines with the `k23` files (arms `ga`, `bo`; `live/baselines/` also holds `random` and the K = n runs with the 2-edit hyper-parameters).

### 6.2 Tuning (`eval/tune_baselines.py`, validation tasks only)

Tuning tasks: 300 validation parents × 1 goal (seed 5, medium tier), identical for both libraries; setting K = n, B = 50, seed 0. Objective = mean over B ∈ {5, 10, 20, 50} of main-oracle success@B. Grid: **8 GA configurations** (P ∈ {3, 6, 12} × p_mut ∈ {0.5, 1.0}, plus P = 6 with p_two = 0 and p_two = 1) and **12 BO configurations** (default plus single and paired variations of noise, l1, l2, sf2, w2, n0).

```bash
python eval/tune_baselines.py grid   METHOD               # prints the numbered configurations
python eval/tune_baselines.py run    METHOD CFG [--workers 15]   # one array task per configuration -> <live>/tune/{method}_{cfg:02d}.pkl
python eval/tune_baselines.py select METHOD                      # -> <live>/tuned_hp_{LIB}_{method}.json (copy into configs/baseline_hp_kn_lib*.json)
# final test runs
python eval/run_baselines_live.py random 2|3|n
python eval/run_baselines_live.py ga|bo 2|3                                 # default hp (k23 file)
python eval/run_baselines_live.py ga|bo n --hp_json configs/baseline_hp_kn_lib40.json --out_name baselines_tuned
```

Chosen configurations on validation (objective 0.4308 for GA/40 fragments; 0.4933 BO/40; 0.3667 GA/19; 0.4900 BO/19). On the test tasks, for K = n and 40 fragments the retuned BO is slightly *below* the 2-edit-tuned BO at B ≥ 10 (≤ 0.015); the paper uses the retuned arm. Cost: tuning ≈ 64 CPU-hours, final tuned runs ≈ 69 CPU-hours, K = 2/3/n runs of the three methods on 40 fragments ≈ 141 CPU-hours (Slurm accounting).

### 6.3 Claude Sonnet baseline

* Call: `claude -p --model sonnet --tools "" --output-format json --system-prompt "You are a careful polymer chemist. Follow the output format exactly."` (no tools; the cost log records the model as `claude-sonnet-5-5`; sampling temperature is the CLI default and **unknown**). Requires the Claude Code CLI with access to the model.
* Tasks S300 (Section 2.2), K = n, B = 40, turn cap 3 × B; tasks processed in lockstep rounds, 10 tasks per call, 6 calls in parallel; actions are logged to `actions.jsonl` (resumable), cost per call to `cost.jsonl`.
* Per turn the model receives the instruction text (rules; predictor numbers are polyBERT-based predictions; `*` = chain ends; editable side chains are tagged `:1, :2, …` in the parent SMILES; one edit replaces the whole side chain at one tagged site by one fragment, a site at most once per structure; all 40 fragments with SMILES; every new structure costs 1 query, the parent is free; chemistry hints such as "bulky, rigid or polar groups raise Tg, flexible alkyl/alkoxy groups lower Tg, conjugating/electron-withdrawing groups change gap and EA"), and per task: targets (property, unit, parent value, window, keep/change), parent tagged SMILES, number of sites, max edits, queries and turns used, a history table `id | edits | predicted values [ok/violated] | SMILES (cannot be extended)`, and the result of its last action. It answers with one JSON object `{"<task_id>": {"from": id, "site": n, "fragment": "name"}}`: pick a structure from the history (0 = parent) and add **one** edit. Illegal answers (unknown site/fragment, site already edited, invalid id, no effect) cost a turn, not a query.
* **Main line is run in two stages:** `python eval/claude_baseline.py n --B 20` then `python eval/claude_baseline.py n --B 40 --out DIR2 --resume_from DIR1/claude/claude_Kn` (replays the logged B = 20 actions, then continues with the budget in the prompt raised from 20 to 40). Six-property and fused-ring settings: a single run with `--B 40` under `KWW_SETTING=sixprop|fused`.
* Output: `<live dir>/claude/claude_Kn/result.pkl`.
* Cost (this was real money): main line **$160.82** (B ≤ 20 stage $67.31 + extension stage $93.51), six-property **$259.78**, fused-ring **$177.36**; illegal-action rates 1.2 % (main), 1.26 % (six-property), 0.93 % (fused).

---

## 7. Experiment-to-paper map

Paper sources: `keep_what_works_paper_release/overleaf/{main.tex, sections/*.tex, tables/, figs/}`; figure/table code in `figures/` of this repository (every number in the text is a LaTeX macro from `tables/numbers.tex`, generated by `figures/scripts/make_tables.py`).

| paper item | what it shows | experiment(s) | stored summary → paper script |
|---|---|---|---|
| Fig. 1 (overview, `fig_overview_v2`) | worked example: one real task, 3-edit chain of the Qwen editor | live traces of `qwen_drl` seed 0 | `overview_example.json` → `overview_prep.py`, `fig_overview.py` |
| Fig. 2 (`fig_searchspace`) | edit-space size N_j, tree and budget | formula | `results.json` → `figs_src/mk_searchspace.py` |
| Fig. 3 (`fig_pipeline`) | three training stages + live deployment | diagram | `figs_src/fig_pipeline.tex` |
| Fig. 4 / Table 1 (`fig_efficiency`, `tab_main`) | success@B and robust success of editors vs random/GA/BO, Claude on S300 | S5 live runs (40 fragments, K = n), baselines, Claude | `results.json` → `make_figs.py`, `make_tables.py` |
| Fig. 5 (`fig_library`) | 19 → 40 fragments gain, lead over BO | same families under `KWW_FRAGSET=19` and `40`, same tasks | `results.json` → `make_figs.py` |
| Fig. 6 (`fig_chains`), Table edit cap (`tab_cap`) | cap K = 2/3/n; depth of first solutions; gain of chain-aware training over supervised and over the placebo | `*_sft`, `*_rl` K = 2,3,n; `*_dsft`, `*_c2` | `results.json` → `make_figs.py`, `make_app_tables.py` |
| robustness (`fig_robust`) | two-oracle RL: robust success +, main success flat | `*_sft` vs `*_rl` vs `*_drl` | `results.json` → `make_figs.py` |
| Fig. 7 (`fig_transfer`) | six properties with 7 unseen request sets; fused rings zero-shot; robust@5 in both | `shifts/`, `eval/` under `KWW_SETTING=sixprop|fused` | `sixprop40_summary.json`, `fused40_summary.json` → `make_figs.py` |
| appendix `fig_validity` | oracle vs measured Tg changes, DFT gap/EA, editor ranking | `validation/` | `validity_data.{json,npz}` → `fig_validity.py` |
| appendix `fig_expert_iteration`, `fig_ei` | diagram; success after each EI round (seed 0) | `*_dsft_r1/r2` | `extra.json` → `make_extra_figs.py` |
| appendix `fig_oracles` | diagram of the three oracles | — | `figs_src/fig_oracles.tex` |
| appendix `fig_sites`, `tab_sites` | success by number of sites; lead grows from +0.172 (1 site) to +0.501 (8 sites) at B = 5 | main runs | `extra.json` → `make_extra_figs.py`, `make_app_tables.py` |
| appendix `fig_goals`, `tab_goals` | by request set / number of fixed properties | main runs | `extra.json` |
| appendix `fig_queries`, `fig_searchcount` | queries to reach 25/50/70 % success; size of the search space covered by 40 queries | main runs, formula | `extra.json`, `results.json` |
| appendix `tab_full40`, `tab_full19` | full results with 95 % intervals, all arms | main runs, both libraries | `results.json` → `make_app_tables.py` |
| appendix "Larger edit spaces" | exact ceilings: allowing a third edit raises the share of solvable tasks from 0.611 to 0.686 (main) and 0.446 to 0.539 (robust) | enumeration pilot on 20,000 medium tasks of the 19-fragment line | numbers in the appendix text (`appendix_facts`) |
| appendix proofs | size of edit space, ranking principle, supervised optimum, telescoping of the shaped reward, leave-one-out policy gradient, bootstrap | derivations | — |

The main text has exactly 8 pages (Impact Statement opens page 9); 20 pages in total.

---

## 8. Six-property and fused-ring shifts

Both shifts reuse the **40-fragment library, the same oracles, K = n, B ≤ 40, 4,000 tasks** and the same baselines; Claude runs on 300 tasks of each.

### 8.1 Six properties, seven request sets never seen in training

* Properties: Tg, Egc, Eea, Td, rho, CED (`KWW_SETTING=sixprop` → `MAIN_PROPS = Tg,Egc,Eea,Td,rho,CED`, `NP = 6`; goal vector and prompt list six properties; goal scales from the same single-edit statistic).
* Request sets: all 2- and 3-subsets of the six properties = **35 sets**. The four original sets over {Tg, Egc, Eea} are always trained on; of the 31 others, **7 are held out** (a seeded random quarter: `default_rng(7)` permutation, `HELD_SETS` in `kww/tasks.py`; with properties numbered 0–5 in the order above: {0,1,5}, {1,2,4}, {1,3,5}, {1,4}, {2,3,5}, {2,4,5}, {3,5}). Training/validation goals sample from the other 28 sets (`KWW_REQSET=train`); all test goals come from the 7 held-out sets (`KWW_REQSET=heldout`).
* Training: the main-line recipe S3 + S4 (SFT, then two-oracle RL), 40-fragment trees labelled with all six properties (values come from the same `values_pb` files, which hold ten properties); checkpoints in `lib40/ckpt_6p/`. Editor arms: `graph_sft`, `graph_rl`, `qwen_sft`, `qwen_rl` — no long-chain stage.
* Test set: the same 1,000 test parents as the main line × 4 goals from the held-out request sets (medium tier, seed 2026) = 4,000 tasks: `KWW_SETTING=sixprop KWW_FRAGSET=19 KWW_REQSET=heldout python shifts/freeze_sixprop_tasks.py` → `lib40/live_6p/lt_6p.pkl`.
* Baselines use the 40-fragment hyper-parameters of the main line (`baseline_hp_kn_lib40.json` for K = n).
* Seeds: graph editors 3, Qwen editors **2** (third seed pending, Section 13.1).

```bash
export KWW_FRAGSET=40 KWW_SETTING=sixprop
python train/train_sft.py --seed S                                          # KWW_REQSET unset = train
torchrun --standalone --nproc_per_node=4 train/train_sft_qwen.py --seed S
python train/train_rl.py --seed S ; python train/train_rl_qwen.py --seed S
export KWW_REQSET=heldout
sbatch ... slurm/array_job.sbatch configs/lists/eval_sixprop.txt   # = python eval/run_editor_live.py {graph,qwen}_{sft,rl} S n --B 40 (S = 0,1,2) + random/GA/BO n --B 40
python eval/claude_baseline.py n --B 40
python eval/summarize_shift.py                                              # -> live_6p/summary.json
```

### 8.2 Fused-ring polymers, zero-shot

* Test parents: 1,000 fused-ring parents from the family-disjoint test fold of the fused-ring data set (rows that are *not* editable under the strict policy but are under `protect_system`: 98 % of polyOne rows are editable there instead of 33 %), ≤ 60 heavy atoms, 1–8 sites, not training parents of the main line; site-count allocation as S4000 (50/150/200/200/150/100/75/75); 4 medium goals each (4,000 tasks).
* Editors: the **main-line checkpoints, trained on the original polymers only** (zero-shot); the live environment applies `RING_POLICY = protect_system`: edits never open or alter a fused or bridged ring system that touches the backbone; the whole system is protected.
* Oracles: the same PB3 + TF-B as the main line; goal scales are the main-line scales.

```bash
# data domain (run directory fused/): canonicalise -> fused rows -> parents -> trees (only the test fold is needed)
export KWW_SETTING=fused KWW_RUN_DIR=$KWW_DATA_ROOT/fused
python data_prep/preprocess_polyone.py SHARD CHUNK NCHUNKS   # as in S0, written to fused/data/pre
python data_prep/make_split_fused.py                       # fused rows; rows editable in the main domain keep their fold, new rows inherit the fold of their core family
python data_prep/select_parents_fused.py test_f 5000 3     # 5,000 fused test parents, cap 3 per core family (MAX_HEAVY=60)
python data_prep/build_trees.py test_f 46
python shifts/freeze_fused_tasks.py                        # -> lib40/live_fused/lt_fused4000.pkl
unset KWW_RUN_DIR ; export KWW_FRAGSET=40 KWW_SETTING=fused
sbatch ... slurm/array_job.sbatch configs/lists/eval_fused.txt      # editors + random/GA/BO
python eval/claude_baseline.py n --B 40
python eval/summarize_shift.py                             # -> live_fused/summary.json
```

`freeze_fused_tasks.py` draws 1,000 of the 5,000 fused test parents (seed 11, site-count allocation 50/150/200/200/150/100/75/75) after removing those that are training parents of the main line (checked against `lib19/data/parents_train.parquet`), and four medium goals per parent (seed 2026); the frozen file stores the parents, so the test set is fixed once written.

---

## 9. Key results

All numbers: 4,000 frozen tasks, 40 fragments, live editing with up to n edits, three seeds per editor, one run per baseline, 95 % parent-clustered bootstrap intervals in the paper's appendix tables. "Robust" = also confirmed by the held-out audit oracle.

### 9.1 Main comparison (Table 1)

| method | success@2 | @5 | @20 | @40 | robust@2 | @5 | @20 | @40 |
|---|---|---|---|---|---|---|---|---|
| Random | 0.109 | 0.206 | 0.355 | 0.429 | 0.052 | 0.103 | 0.218 | 0.279 |
| Genetic algorithm | 0.100 | 0.209 | 0.460 | 0.581 | 0.049 | 0.111 | 0.292 | 0.388 |
| Bayesian optimisation | 0.109 | 0.259 | 0.582 | 0.678 | 0.052 | 0.138 | 0.368 | 0.462 |
| Graph editor, SFT | 0.486 | 0.626 | 0.712 | 0.738 | 0.225 | 0.334 | 0.488 | 0.548 |
| &nbsp; + long-chain training | 0.510 | 0.653 | 0.728 | 0.752 | 0.248 | 0.372 | 0.525 | 0.575 |
| &nbsp; + two-oracle RL | 0.477 | 0.641 | 0.721 | 0.744 | 0.279 | 0.428 | 0.565 | 0.599 |
| Qwen3-1.7B editor, SFT | 0.507 | 0.648 | 0.723 | 0.746 | 0.241 | 0.346 | 0.490 | 0.550 |
| &nbsp; + long-chain training | 0.511 | 0.661 | 0.734 | 0.757 | 0.247 | 0.371 | 0.527 | 0.577 |
| &nbsp; + two-oracle RL | 0.497 | 0.655 | 0.735 | 0.753 | 0.273 | 0.418 | 0.554 | 0.595 |

* The editor reaches 0.655 at 5 queries (2.5× BO, which needs 20 queries to reach 0.582); both editors lead every search baseline at every budget. Queries to solve half of the tasks: editor 3, BO 14 (4.7× more), GA 26 (8.7×), random: not within 40. BO closes most of the gap only at 40 queries (0.678 vs 0.753).
* The audit oracle confirms 55 % of the editor's solutions at 2 queries and 79 % at 40, against 48 % and 68 % for BO; robust@5 is 3.0× BO's.
* Two-oracle RL raises robust success at 5 queries by +0.099 (graph, on top of the supervised editor) and +0.068 (Qwen) while main-oracle success stays within 0.02 from 5 queries on; chain-aware training adds +0.024 (Qwen) / +0.038 (graph) robust@5 over the supervised editor and +0.017 / +0.023 over the placebo; live GRPO on top of long-chain training adds +0.048 (Qwen) / +0.056 (graph) robust@5.
* Where the editor helps (B = 5): +0.172 over BO for parents with 1 site (0.372 vs 0.200) and +0.501 with 8 sites (0.748 vs 0.247); at B = 40 the lead is +0.06…+0.10 for 2–8 sites and level at one site (0.408 vs 0.415, only 40 candidates exist). Goals that fix two properties are hardest (0.345 vs 0.065 for BO at B = 5). Success@40 by request set: Tg+Egc 0.739, Tg+Egc+Eea 0.625, Tg+Eea 0.828, Egc+Eea 0.817.

### 9.2 Claude Sonnet with feedback (300 tasks, B ≤ 40)

| method (same 300 tasks) | main@2 | @5 | @20 | @40 | robust@40 |
|---|---|---|---|---|---|
| Claude Sonnet | 0.180 | 0.387 | 0.637 | 0.763 | 0.313 |
| Qwen editor (`qwen_drl`) | 0.547 | 0.690 | 0.774 | 0.796 | 0.618 |
| graph editor (`graph_drl`) | 0.511 | 0.676 | 0.761 | 0.789 | 0.631 |
| Bayesian optimisation | 0.100 | 0.260 | 0.617 | 0.727 | 0.473 |
| Genetic algorithm | 0.107 | 0.230 | 0.497 | 0.583 | 0.370 |
| Random | 0.100 | 0.237 | 0.367 | 0.460 | 0.293 |

Claude is above BO at 5 queries, level with it at 20 and 40 and trails the editors clearly up to 20 queries; at 40 queries main-oracle intervals of Claude [0.715, 0.814] and the Qwen editor [0.750, 0.839] overlap. Its audit-confirmed success is 0.313 at 40 queries against 0.618.

### 9.3 Library size and chain length

* 19 → 40 fragments (same tasks, paired): Qwen editor +0.051 @2, +0.070 @5, +0.084 @20; graph editor +0.060 @2, +0.074 @5, +0.077 @20; random/GA/BO change by at most 0.03 up to 10 queries. Success of the 19-fragment Qwen editor: 0.445/0.585/0.651/0.667 at 2/5/20/40; BO (19 fragments, retuned): 0.108/0.270/0.577/0.646 — the lead over BO grows with the library at every budget.
* Edit cap (success@5 / @20, 40 fragments): Qwen SFT K = 2: 0.569/0.654, K = 3: 0.623/0.704, K = n: 0.648/0.723; Qwen two-oracle RL 0.588/0.658, 0.633/0.706, 0.653/0.727; graph SFT 0.556/0.646, 0.602/0.691, 0.626/0.712; graph RL 0.571/0.650, 0.617/0.701, 0.636/0.723; BO (tuned per cap) 0.260/0.507, 0.282/0.570, 0.259/0.582; GA 0.206/0.442, 0.208/0.458, 0.209/0.460; random 0.213/0.381, 0.223/0.390, 0.206/0.355.
* First solutions of the Qwen final editor have 1 edit in 41 %, 2 edits in 34 %, 3 in 15 %, ≥ 4 in 9 % of tasks (graph: 40 / 35 / 16 / 10 %).
* Expert-iteration rounds (Qwen, seed 0, robust@5): 0.344 (SFT) → 0.370 → 0.370 → 0.371 (round 3); graph 0.342 → 0.366 → 0.372 → 0.371 — the gain arrives in round 1.

### 9.4 Shifts

**Six properties, 7 unseen request sets** (graph 3 seeds, Qwen 2 seeds; `qwen_rl` = SFT + two-oracle RL):

| method | main@2 | @5 | @20 | @40 | robust@5 |
|---|---|---|---|---|---|
| Qwen SFT + RL | 0.363 | 0.508 | 0.603 | 0.621 | 0.316 |
| Graph SFT + RL | 0.339 | 0.492 | 0.594 | 0.624 | 0.312 |
| Bayesian optimisation | 0.068 | 0.169 | 0.456 | 0.563 | 0.088 |
| Genetic algorithm | 0.072 | 0.141 | 0.343 | 0.457 | 0.070 |
| Random | 0.068 | 0.125 | 0.239 | 0.301 | 0.067 |
| Claude Sonnet (300 tasks) | 0.127 | 0.240 | 0.487 | 0.557 | 0.140 |

On the 300 Claude tasks the Qwen editor reaches 0.570 at 40 (Claude 0.557, level) but audit-confirmed 0.408 vs 0.210. **These two-seed Qwen numbers change when the third seed is added.**

**Fused-ring polymers, zero-shot** (main-line editors, 3 seeds): Qwen final editor main@2/5/20/40 = 0.425 / 0.586 / 0.675 / 0.695 and robust@5 = 0.372; graph final editor 0.401 / 0.569 / 0.665 / 0.689, robust@5 0.383; BO 0.114 / 0.261 / 0.562 / 0.659, robust@5 0.150; GA 0.117 / 0.216 / 0.443 / 0.560; random 0.114 / 0.206 / 0.351 / 0.423; Claude (300 tasks) main@5 0.367, @40 0.697 (editors on the same tasks 0.706 at 40), robust@40 0.293 vs 0.579 for the Qwen editor.

### 9.5 Oracle fidelity and validation

PB3 static MAE 2.33 K / 0.0139 eV / 0.0104 eV (Tg/Egc/Eea) on 14,597 held-out one-edit pairs; change error 3.98 K / 0.0227 eV / 0.0201 eV against 51.3 K / 0.478 eV / 0.322 eV for predicting no change. Against measurements: Tg change r = 0.82, sign 82 % (14,167 pairs); DFT gap r = 0.83 (sign 88 %), EA r = 0.70 (sign 80 %); editor-ranked first child moves Tg the right way in 64 % of tasks (random 44 %, oracle ranking 58 %).

---

## 10. Compute and cost

Numbers are from Slurm accounting of the original runs (elapsed time × allocated devices, including requeued or resumed attempts) and are therefore upper-bound-ish estimates; "unknown" where no record exists. Hardware: Slurm cluster with H100/H200-class GPUs (Qwen SFT used 4 GPUs per job; everything else 1 GPU), CPU nodes for trees, baselines and the Claude driver. Heavy CPU preparation (19-fragment trees) ran on a local 96-core machine.

| stage | resource | amount |
|---|---|---|
| S0 trees, 40 fragments (20,000 train + 2,499 val + 3,000 test parents) | CPU | ≈ 150 CPU-h |
| S0 trees, 19 fragments (90,000 train + val + test parents), polyOne preprocessing | CPU | unknown (96-core machine) |
| S1 PB3: fingerprints + 3 heads | GPU | ≈ 0.7 GPU-h |
| S1 TF-A / TF-B (80 epochs each) | GPU | ≈ 77 / ≈ 98 GPU-h (single jobs 28–35 h, resumable) |
| S1 labelling trees (PB3, TF-A, TF-B) | GPU | ≈ 2 GPU-h per oracle (40 fragments), ≈ 3 GPU-h per oracle and split group (19 fragments) |
| S3 SFT graph, 3 seeds | GPU | ≈ 1.3 GPU-h (0.4 each) |
| S3 SFT Qwen, 3 seeds | GPU | ≈ 289 GPU-h (≈ 96 each: 4 GPUs × ≈ 24 h) |
| S4 two-oracle RL, graph / Qwen, 3 seeds | GPU | ≈ 0.9 / ≈ 8.6 GPU-h |
| S5 expert iteration, 3 rounds × 3 seeds × 2 families | GPU | chain generation ≈ 29 GPU-h, training ≈ 4.4 GPU-h, placebo ≈ 3 GPU-h |
| S6 live GRPO, 3 seeds × 2 families | GPU | ≈ 14.4 GPU-h |
| S7 live evaluation of the editor arms (40 fragments) | GPU | measured: the 36 K = 2/3/n runs of the SFT and RL arms took ≈ 38 GPU-h (≈ 1 GPU-h per run on average); order of 100 GPU-h for all editor runs (**exact total unknown**) |
| S7 baselines: tuning / final tuned runs / K = 2, 3, n on 40 fragments | CPU | ≈ 64 / ≈ 69 / ≈ 141 CPU-h |
| S7 Claude Sonnet, three runs of 300 tasks × 40 queries | API | **$160.82** main + **$259.78** six-property + **$177.36** fused = **$597.96** |
| S8 six-property SFT Qwen (3 seeds) / RL / graph / live eval | GPU | ≈ 295 / ≈ 6 / ≈ 2.3 / ≈ 8 GPU-h |
| S9 DFT campaign (1,267 molecules) | CPU | unknown (run on a separate CPU allocation; ORCA / xTB / PySCF) |

Totals (my sum of the rows above, estimate): ≈ 950 GPU-h for the 40-fragment line, the six-property and the fused-ring shifts; ≈ 450 GPU-h more for the 19-fragment ablation (Qwen SFT ≈ 90 GPU-h per seed, deep line and live evaluation). The Slurm accounting of every `kww2_` job of the project, including all development and discarded runs, sums to ≈ 6,800 GPU-h and ≈ 93,000 CPU-h.

Wall-clock of one full pass of the main line on a cluster with free GPUs, ignoring queueing: oracles (≈ 35 h, parallel) → trees → SFT (Qwen ≈ 24 h, 4 GPUs) → RL (≈ 3 h) → expert iteration (3 rounds, ≈ 1 h each for graph, ≈ 3 h for Qwen) → live GRPO (≈ 2.5–5 h) → live evaluation (≈ 1–2 h per run, arrays) — roughly 3–4 days end to end per seed.

---

## 11. Pitfalls and invariants

1. **Frozen tasks are shared.** `eval/freeze_tasks.py` runs once under `KWW_FRAGSET=19` and asserts the pickle does not exist; all libraries and settings evaluate S4000. Never re-freeze with another seed, and never evaluate a library on different parents — the 19 vs 40 comparison is paired on tasks.
2. **Goal scales are shared.** `scales_pb.npz` is computed from the 30,000 original 19-fragment training parents and copied to `lib40/data`; do not recompute under 40 fragments (the editor's goal features and the frozen goals depend on them; the checkpoint stores its scales and `run_editor_live.py` asserts they match).
3. **Audit oracle never in training.** TF-B appears only in evaluation (robust success). RL uses TF-A (reward, success bonus, validation). The partner change is *transported* to the main parent value, never used raw.
4. **No early stopping in evaluation.** The editor never sees success flags; success@B comes from the trace of a run to 50 queries. Early stopping would change the sampled rollouts.
5. **Query accounting.** The parent is free and a query is a distinct canonical non-parent structure; illegal or duplicate proposals cost nothing. Any new baseline must use `LiveEnv` so that this holds.
6. **Seeds.** Seed `s` of a stage starts from seed `s` of the previous stage. Evaluation RNG is `(s+1)·1,000,003 + task index`; baselines run once with `--seed 0`. A family's per-task success is the mean over its seeds, so intervals are over parents, not over seeds.
7. **`K` argument** is the string `2`, `3` or `n`; output file names contain `K2`, `K3`, `Kn`. `summarize_shift.py` looks for the K = n baselines in `baselines_tuned/` first, then `baselines/`.
8. **Baseline hyper-parameters:** K = 2, 3 use the `k23` files (default), K = n uses `--hp_json configs/baseline_hp_kn_lib{19,40}.json --out_name baselines_tuned`; `KWW_HP_JSON` is inherited by spawned workers.
9. **Fork before CUDA.** `gen_chains.py`, `rl_live.py` and `run_editor_live.py` create the `multiprocessing.Pool` before importing torch/CUDA (workers are forked); keep this order when editing.
10. **Library switch changes shapes.** `KWW_FRAGSET` changes `N_FRAG` (19/40), `N_ACT` (8·N_FRAG+1) and the default SFT epochs (12 vs 54); a checkpoint trained under one library cannot be loaded under the other.
11. **Qwen weights.** Qwen3-1.7B must be present locally (`KWW_QWEN_DIR` or the path stored in the checkpoint); `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are set by default in `kww/pbcommon.py`. bf16 backbone, trainable LoRA/head parameters in fp32, gradient checkpointing (`--no_gc` to disable).
12. **polyBERT input form.** Strings are fed in `[*]` form (`kww/pbcommon.py::to_pb`), not as `*`.
13. **Validation of RL checkpoints** uses the partner oracle (TF-A transported), not TF-B; the best checkpoint is chosen by robust success averaged over B ∈ {1, 5, 20}, and the iteration-0 SFT checkpoint is kept unless beaten.
14. **Numbers in the paper are macros.** Never type a result into the LaTeX sources: regenerate `tables/numbers.tex` (`figures/scripts/make_tables.py`). Text that quotes a number must use a macro or be checked against `results/json/*.json`.
15. **Real money.** The Claude baseline costs ≈ $160–260 per 300-task run; it is resumable (`actions.jsonl` replay) and the cost log is `cost.jsonl`. Do not launch it for debugging; use `--limit`-style small runs elsewhere.
16. **Expert trees are library specific.** Trees, states and label directories of `lib19` and `lib40` differ even though parents are shared; `rows.parquet`, `parents_*.parquet`, `scales_pb.npz` are the shared files.
17. **Licence of derived artefacts.** Labels and the oracles trained on them derive from polyOne; the terms of the polyOne licence (`raw/polyone/LICENSE`) apply to redistribution of derived data and weights. A release decision for weights and data has **not** been made.
18. **Stale numbers.** Anything in the data root named `results_before_retune.json` or under old dev reports (19-fragment-only, 2-edit tabulated, pre-retune baselines) belongs to superseded protocols; the paper's numbers come from the summaries listed in Section 7.

---

## 12. Reproduction recipe

### 12.1 Environment

Python 3.10; `pip install -r requirements.txt` pins numpy 2.2.6, scipy 1.15.3, pyarrow 20.0.0, rdkit 2025.9.6, torch 2.6.0, transformers 4.56.2, peft 0.17.1 (CUDA GPU with bf16). DFT validation additionally: GFN2-xTB (`xtb`, path via `KWW_XTB`), ORCA, PySCF. Claude baseline: the Claude Code CLI (`claude`) with model access. Weights: polyBERT (local copy, `KWW_POLYBERT_WEIGHTS`) and Qwen3-1.7B (`KWW_QWEN_DIR`).

```bash
export KWW_DATA_ROOT=/path/with/lots/of/space      # polyOne raw shards in $KWW_DATA_ROOT/raw/polyone
source configs/env.sh                               # KWW_FRAGSET=40 (main line; 19 = ablation), KWW_SETTING=main, KWW_PYTHON
# Slurm: sbatch --array=0-N slurm/array_job.sbatch configs/lists/LIST.txt   (one list line per array task; Qwen SFT: slurm/torchrun_job.sbatch)
# Lists: train_sft_{graph,qwen}, train_rl_{graph,qwen}, long_chain_{gen,train,placebo}_r{1,2,3}, long_chain_rl, eval_editors_{cap,long_chain,rounds}, eval_baselines, eval_sixprop, eval_fused
```

### 12.2 Order of execution (dependencies)

```
S0  preprocess_polyone -> make_split -> select_parents(+_b) -> build_trees -> precompute_states        (lib19 first; lib40: prefixes)
S1  pb_embed -> pb_fit_head x3 -> pb_combine ;  train_oracle (TF-A, TF-B) ;  label_trees_pb (pb) ; label_trees (tfa, tfb)
    goal_scales (lib19) -> copy scales_pb.npz, rows.parquet, parents_*.parquet to lib40/data
S2  freeze_tasks (lib19)
S3  lists train_sft_graph, train_sft_qwen      (seeds 0,1,2)
S4  lists train_rl_graph, train_rl_qwen        (after S3, same seed)
S5  long_chain_gen_r1 -> long_chain_train_r1 -> long_chain_gen_r2 -> long_chain_train_r2 -> long_chain_gen_r3 -> long_chain_train_r3   (after S3; long_chain_placebo_r{1,2,3} for the placebo)
S6  list long_chain_rl                          (after S5 r3)
S7  lists eval_editors_{cap,long_chain,rounds}, eval_baselines ; tune_baselines (optional, reselects configs/baseline_hp_kn_*) ; claude_baseline
S8  shifts: freeze_sixprop_tasks / freeze_fused_tasks, six-property S3-S4, run_editor_live, summarize_shift
S9  validation/ scripts
S10 figures/: scripts/aggregate.py -> results/json/results.json -> figures/run_all.sh -> figures/out/{figs,tables}
```

Everything that writes a file skips existing outputs (trees, labelled shards, live runs, baseline runs), so arrays can be re-submitted safely. Training scripts write checkpoints to the paths of Section 3.4 by default (`--out`/`--init` default to `<run dir>/ckpt`).

### 12.3 Smoke checks on a new installation

* After S0–S2: `lt_s4000.pkl` holds 4,000 tasks over 1,000 parents with 200/600/800/800/600/400/300/300 tasks for 1…8 sites; parents files hold 30,000 / 2,499 / 5,000 rows (train/val/test) for `lib19`; `lib40` trees: 80 train and 10 val shards.
* After S1: PB3 validation MAE per head ≈ 2.5 K / 0.017 eV / 0.012 eV; TF-A and TF-B static test MAE ≈ 4.1 K / 0.032 eV / 0.026 eV; `goal_scales.py` prints scales ≈ (15.567, 0.15637, 0.10425) for (Tg, Egc, Eea) with 30,000 parents.
* After S3–S6 (one seed): `eval/run_editor_live.py qwen_drl 0 n` reproduces for the Qwen final editor success@5 ≈ 0.655 and robust@5 ≈ 0.42 on the 4,000 tasks (the paper's three-seed means: 0.655 / 0.418); `random n` gives ≈ 0.206 at 5 queries. Use `--limit 400` first for a quick check (only the first 400 tasks).
* Live K = 2 vs tabulated evaluation of the same checkpoint agree within 0.015 success.

### 12.4 Reproducing the paper from the stored summaries

`bash figures/run_all.sh` regenerates all 16 figures, 7 table files and `tables/numbers.tex` from `results/json` and `figures/data` into `figures/out/` (or `$KWW_PAPER_OUT`), without any experiment code or checkpoints: numpy, matplotlib >= 3.8 and pillow, plus `pdflatex` for the four TikZ diagrams. The outputs are identical to the figures and tables of the Overleaf project (tables byte for byte, figures pixel for pixel at 150 dpi). `figures/data` holds the plot data that are not result summaries: the points of the oracle-validity figure (`validity_data.{json,npz}`), the molecule renderings of Fig. 1 (`overview_imgs/`; the example itself is `results/json/worked_example.json`) and `extra_numbers.md`. `results/json` itself is rebuilt from raw traces by `figures/scripts/aggregate.py`, `extra_analysis.py`, `overview_prep.py` and `export_validity.py` (`KWW_DATA_ROOT` required; `figures/README.md`). The Overleaf project of the paper is in the sibling repository `keep_what_works_paper_release`.

---

## 13. How to extend

### 13.1 Add a third seed to the six-property Qwen editors (planned update)

```bash
export KWW_DATA_ROOT=... KWW_FRAGSET=40 KWW_SETTING=sixprop
torchrun --standalone --nproc_per_node=4 train/train_sft_qwen.py --seed 2        # or: sbatch slurm/torchrun_job.sbatch with the line `--seed 2`  -> lib40/ckpt_6p/qwen_sft_s2.pt   (≈ 96 GPU-h)
python train/train_rl_qwen.py --seed 2                                            # -> qwen_rl_s2.pt                  (≈ 3 GPU-h)
export KWW_REQSET=heldout
python eval/run_editor_live.py qwen_sft 2 n --B 40 ; python eval/run_editor_live.py qwen_rl 2 n --B 40     # the two seed-2 lines of configs/lists/eval_sixprop.txt
python eval/summarize_shift.py                                                    # -> live_6p/summary.json (Claude and baselines unchanged)
```

Then copy the new summary to `results/json/sixprop40_summary.json`, run `bash figures/run_all.sh` and copy `figures/out/{figs,tables}` into the Overleaf project of the paper repository, update the seed statements ("two for the Qwen editors in the six-property setting" in `overleaf/sections/experiments.tex`, the hyper-parameter table caption and the "Six properties" paragraph in `overleaf/sections/appendix.tex`), recompile and confirm that the main text still ends on page 8; refresh the six-property numbers of Section 9.4 and the seed note at the top of this guide. A further seed for any other family follows the same pattern (`--seed 3` of every stage; the evaluation RNG follows the seed automatically).

### 13.2 New fragments or a new library size

Add fragments to `FRAGMENTS` in `kww/editor.py` (name → SMILES with `*` attachment; the order defines the index, so append only), extend the allowed values of `LIB` in `kww/paths.py` and the library-dependent defaults (`--epochs`, `configs/baseline_hp_*`), rebuild the trees (S0), relabel (S1), retrain (S3–S6) and retune the baselines (Section 6.2). The goal scales and the frozen tasks stay unchanged (parents are shared), which keeps comparisons paired.

### 13.3 New properties or request sets

`PROPS` in `kww/chem.py` lists the ten label columns; `MAIN_PROPS` in `kww/paths.py` selects the active ones (extend the `SETTING` switch); request sets are enumerated in `kww/tasks.py` (`ALL_SETS`, `ORIG_SETS`, `HELD_SETS`, `TRAIN_SETS`). The goal vector is sized by the number of properties (`GOAL_DIM`, 7 per property + 4) in `kww/policy.py`; the Qwen prompt lists one line per requested property. New scales are computed by `data_prep/goal_scales.py` for all ten properties at once.

### 13.4 New oracle or predictor

Oracle classes live in `kww/oracle.py` (`load_oracle` dispatches on the checkpoint's `arch`: `pb` = polyBERT heads, otherwise SMILES transformer); implement a new `arch`, label trees (`oracles/label_trees*.py`), and pick roles (main/partner/audit) through `ORACLE_PB`, `ORACLE_TFA`, `ORACLE_TFB` in `kww/paths.py`. Keep three distinct predictors: the audit one must never enter training.

### 13.5 New editor architecture

Implement the interface of `Policy` (graph) or `QwenPolicy` (text): a forward that returns logits over `N_ACT` actions given (state, goal features, depth), plus a `kind` tag and trainable-state save/load in the checkpoint dictionary (keys used by `run_editor_live.py`: `kind`, `scales`, `feedback`, `deep`, and for Qwen `path`, `lora_r`, `lora_alpha`, `trainable`; for the graph editor `d`, `layers`, `state`). Register the family in `families()` of `kww/paths.py`, then reuse S3–S7 unchanged.

### 13.6 New baseline

Implement a task function that proposes structures through `LiveEnv` and records `{edits, pb, tfb, node}` per query (see `task_job` in `eval/run_baselines_live.py`); success curves come from `task_success`/`success_curve`. Tune on the 300 validation tasks of `tune_baselines.py` with the same objective, and run at K ∈ {2, 3, n}.

### 13.7 New experiment on the shifts

A new shift is a (data domain, request sets, ring policy) triple: add a `SETTING` value in `kww/paths.py` (checkpoint directory, live directory, frozen-task file, ring policy), write a `shifts/freeze_*.py`, evaluate the existing editors with `run_editor_live.py`, and summarise with `eval/summarize_shift.py`.

### 13.8 Longer budgets, larger edit spaces

Evaluation already runs to 50 queries (`--B`); curves beyond 40 exist in the raw traces. Deeper trees need no labelling because training beyond two edits is live (S5–S6); the cap `n_sites ≤ 8` is a constant in `kww/policy.py` (`MAX_SITES`) tied to the 25-dim goal vector and the 321-way action space.

### 13.9 Open items (not decided by the code)

Authors and corresponding e-mail of the paper (anonymous placeholders), licence of this repository and of released weights/data (polyOne terms), arXiv posting, the location of the DFT-molecule selection script, and the sampling temperature of the Claude baseline (CLI default).
