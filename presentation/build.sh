#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python3 prepare_notes.py
if command -v tectonic >/dev/null 2>&1; then
    tectonic --keep-logs slides.tex
    tectonic --keep-logs slides_with_notes.tex
elif command -v xelatex >/dev/null 2>&1; then
    for deck in slides slides_with_notes; do
        xelatex -interaction=nonstopmode -halt-on-error "$deck.tex"
        xelatex -interaction=nonstopmode -halt-on-error "$deck.tex"
    done
else
    echo 'Install Tectonic or XeLaTeX, or use Overleaf with XeLaTeX and DejaVu Sans fonts.' >&2
    exit 1
fi
