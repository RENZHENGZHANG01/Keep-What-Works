#!/bin/bash
# usage: build_fig.sh NAME   (figs_src/NAME.tex -> <out>/figs/NAME.pdf; set KWW_PAPER_OUT to change the output root)
cd "$(dirname "$0")"
OUT="${KWW_PAPER_OUT:-../out}"
BUILD=$(mktemp -d)
cp common.tex "$1.tex" "$BUILD"/
( cd "$BUILD" && pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" > "$1.log" 2>&1 ) || { grep -E "^!" -A4 "$BUILD/$1.log" | head -20; exit 1; }
cp "$BUILD/$1.pdf" "$OUT/figs/$1.pdf"
