#!/usr/bin/env bash
# Build main.pdf. Needs forloop.sty (in TeX Live >= 2019 / Overleaf); on older TeX Live
# put it on TEXINPUTS, e.g. TEXINPUTS=.:/path/to/forloop//: ./build.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
pdflatex -interaction=nonstopmode main.tex | grep -E "^!|Overfull|undefined" || true
rm -f main.aux main.bbl main.blg main.log main.out
echo "built main.pdf"
