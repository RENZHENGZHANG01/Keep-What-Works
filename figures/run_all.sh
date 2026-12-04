#!/bin/bash
# Redraws every figure, table and number macro of the paper from results/json and figures/data into $KWW_PAPER_OUT/{figs,tables} (default: figures/out).
#   bash figures/run_all.sh
#   PYTHON=/path/to/python bash figures/run_all.sh           # default: python on PATH (numpy, matplotlib>=3.8, pillow); pdflatex on PATH for the TikZ diagrams
#   KWW_PAPER_OUT=/some/dir bash figures/run_all.sh          # another output folder
#   KWW_RESULTS_JSON=/path/to/results/json bash figures/run_all.sh   # other result summaries (default: results/json of this repository)
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export KWW_PAPER_OUT="${KWW_PAPER_OUT:-$(pwd)/out}"
mkdir -p "$KWW_PAPER_OUT/figs" "$KWW_PAPER_OUT/tables"
echo "== number macros and tables"
"$PY" scripts/make_tables.py            # tables/numbers.tex, tables/tab_main.tex
"$PY" scripts/make_app_tables.py        # tables/tab_full40.tex, tab_full19.tex, tab_cap.tex, tab_sites.tex, tab_goals.tex
echo "== matplotlib figures"
"$PY" scripts/make_figs.py              # fig_efficiency, fig_library, fig_chains, fig_robust, fig_transfer
"$PY" scripts/make_extra_figs.py        # fig_sites, fig_goals, fig_queries, fig_ei, fig_searchcount
"$PY" scripts/fig_validity.py           # fig_validity
"$PY" scripts/fig_overview.py           # fig_overview
echo "== TikZ diagrams"
(cd figs_src && "$PY" mk_searchspace.py > /dev/null)
for f in fig_pipeline fig_searchspace fig_oracles fig_expert_iteration; do bash figs_src/build_fig.sh "$f"; done
echo "done: outputs in $KWW_PAPER_OUT"
