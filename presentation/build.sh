#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
# MacTeX's tools are not always on the terminal PATH.
export PATH="$PATH:/Library/TeX/texbin"
python3 prepare_fonts.py
python3 prepare_notes.py
if command -v tectonic >/dev/null 2>&1; then
    tex_compiler="$(command -v tectonic)"
elif [[ -x /tmp/hardware-presentation-tools/tectonic ]]; then
    tex_compiler=/tmp/hardware-presentation-tools/tectonic
fi
if [[ -n "${tex_compiler:-}" ]]; then
    export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/hardware-presentation-tools/cache}"
    "$tex_compiler" --keep-logs --keep-intermediates slides.tex
    "$tex_compiler" --keep-logs slides_with_notes.tex
elif command -v xelatex >/dev/null 2>&1; then
    for deck in slides slides_with_notes; do
        xelatex -interaction=nonstopmode -halt-on-error "$deck.tex"
        xelatex -interaction=nonstopmode -halt-on-error "$deck.tex"
    done
else
    echo 'Install Tectonic or XeLaTeX, or use Overleaf with XeLaTeX and DejaVu Sans fonts.' >&2
    exit 1
fi
