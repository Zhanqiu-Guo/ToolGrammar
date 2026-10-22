#!/usr/bin/env bash
# Build the ToolGrammar C++ core (toolgrammar/_core*.so). CPU only; any node.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PYTHON:-python}"
SUFFIX=$("$PY" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
g++ -O3 -std=c++17 -shared -fPIC -Wall -Wno-unused-variable \
    $("$PY" -m pybind11 --includes) toolgrammar/csrc/core.cpp -o "toolgrammar/_core$SUFFIX"
echo "built toolgrammar/_core$SUFFIX"
