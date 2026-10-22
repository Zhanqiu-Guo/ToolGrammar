#!/usr/bin/env bash
# Build main.pdf. forloop.sty (LGPL, generated from CTAN's forloop.dtx) is bundled because
# PSC's TeX Live 2018 lacks it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
pdflatex -interaction=nonstopmode main.tex | grep -E "^!|Overfull|undefined" || true
rm -f main.aux main.bbl main.blg main.log main.out
echo "built main.pdf"
