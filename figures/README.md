# Figures and tables

Redraws the 16 figures, 7 table files and the number macros (`tables/numbers.tex`) of the paper from the result summaries in `../results/json` and the plot data in `data/`. No experiment code and no checkpoints are needed.

```
bash figures/run_all.sh                     # writes figures/out/{figs,tables}
KWW_PAPER_OUT=/some/dir bash figures/run_all.sh
PYTHON=/path/to/python bash figures/run_all.sh
```
`python` needs numpy, matplotlib >= 3.8 and pillow; the four TikZ diagrams need `pdflatex` on the PATH. The outputs equal the figures and tables of the Overleaf project (tables byte for byte, figures pixel for pixel). `KWW_RESULTS_JSON` points to another folder with the result summaries.

| path | content |
|---|---|
| `scripts/make_tables.py` | `tables/numbers.tex` (every number quoted in the text is a LaTeX macro) and `tab_main.tex` (Table 1) |
| `scripts/make_app_tables.py` | appendix tables: full results with 95% intervals for 40 and 19 fragments, edit-cap table, success by number of sites and goal type |
| `scripts/make_figs.py` | efficiency, library, chains, robustness, the two shifts (six properties, fused rings) |
| `scripts/make_extra_figs.py` | sites, goals, queries to solve, expert-iteration rounds, search-space size |
| `scripts/fig_validity.py`, `fig_overview.py` | oracle-validity figure, Fig. 1 (worked example) |
| `figs_src/` | TikZ sources of the diagrams (pipeline, edit space, three oracles, expert iteration), `build_fig.sh`, `mk_searchspace.py` |
| `data/validity_data.{json,npz}` | measured (PolyInfo) and DFT pair data of the validity figure |
| `data/overview_imgs/` | molecule renderings of the worked example of Fig. 1 (its structure and numbers are `../results/json/worked_example.json`) |
| `data/extra_numbers.md` | Markdown rendering of `results/json/extra.json` (success by number of sites and goal type) read by `make_app_tables.py` |

## Regenerating the stored data from raw traces

These scripts rebuild `results/json` and `data/` from the raw run traces; they need the data root (`KWW_DATA_ROOT`, layout `lib19/ lib40/ shared/tasks/lt_s4000.pkl ext/`, see the main README) and the Python environment of `requirements.txt`:

```
export KWW_DATA_ROOT=/path/to/data_root
python figures/scripts/aggregate.py        # -> results/json/results.json   (about 10 min)
python figures/scripts/extra_analysis.py   # -> results/json/extra.json
KWW_FRAGSET=40 python figures/scripts/overview_prep.py    # -> results/json/worked_example.json, data/overview_imgs/
python figures/scripts/export_validity.py  # -> data/validity_data.*  (needs $KWW_DATA_ROOT/ext/{tgexp_canon.parquet,pred_tgexp.npz,pairs_tgexp_strict_d1.parquet} and KWW_DFT_DIR with selection.json, smiles.txt, dft_table.json)
```
The shift summaries `sixprop40_summary.json` and `fused40_summary.json` come from `eval/summarize_shift.py` (`<live dir>/summary.json`, copied to `results/json/`). The CSV tables of `results/csv` are flat views of the same JSON files.
