#!/usr/bin/env bash
# Final evaluation: every number in the final report comes from one run of this script.
#
#   OUT=results/<date>_final scripts/run_final.sh [stage ...]
#
# Without arguments all stages run in order. A stage that finished leaves $OUT/.done_<stage> and
# is skipped on the next run (delete the marker, or FORCE=1, to repeat it). Timings need a quiet
# machine: each stage waits until the 1-minute load average is below $MAX_LOAD, and every result
# row carries the load and a CPU calibration time, so disturbed rows can be found afterwards.
#
# Environment: PY (python), BEFORE (checkout of the code before the compile-time optimizations,
# for the before/after stages; skipped when unset), EXTERNAL (other engines for the mask
# benchmark; needs llguidance, outlines-core and lm-format-enforcer), XGR_MAIN_PY (a python
# whose xgrammar is a build of upstream main, for XGrammar's own JIT compilation; skipped when
# unset), XGR_AB (directory with the upstream before/after measurements), BFCL_REQUESTS (length
# of the BFCL stream).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PY:-python}"
OUT="${OUT:-results/final}"
REPEATS="${REPEATS:-5}"
E2E_REPEATS="${E2E_REPEATS:-3}"
MAX_LOAD="${MAX_LOAD:-0.6}"
EXTERNAL="${EXTERNAL-llguidance llguidance@forcing=false outlines lmfe}"
BFCL_REQUESTS="${BFCL_REQUESTS:-1053}"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"

XG1="xgrammar@max_threads=1"
NOLAZY="toolgrammar_cpp@lazy_tools=false"        # the earlier JIT: grammars compiled up front, classification deferred
REF="--check-against $XG1"

quiet() {            # wait (up to 10 min) for the machine to be idle
  for _ in $(seq 60); do
    load=$(cut -d' ' -f1 /proc/loadavg)
    if awk -v l="$load" -v m="$MAX_LOAD" 'BEGIN{exit !(l < m)}'; then return 0; fi
    sleep 10
  done
  echo "WARNING: load average still $load before stage $1" | tee -a "$OUT/warnings.log"
}

stage() {            # stage <name>: run the function of that name once
  local name="$1"
  if [ -e "$OUT/.done_$name" ] && [ -z "${FORCE:-}" ]; then echo "== $name: done, skipping"; return 0; fi
  quiet "$name"
  echo "== $name: start $(date +%H:%M:%S)"
  if "$name" > "$OUT/log_$name.txt" 2>&1; then
    touch "$OUT/.done_$name"; echo "== $name: ok $(date +%H:%M:%S)"
  else
    echo "== $name: FAILED (see $OUT/log_$name.txt)" | tee -a "$OUT/warnings.log"
  fi
}

MASK_TOOLS="demo synthetic:16:nested:medium synthetic:32:enum:low synthetic:32:simple:high bfcl:multiple:32"

# ---------------------------------------------------------------- mask microbenchmarks (RQ1)
mask_json() {        # C++ engines and XGrammar, every mask checked against XGrammar
  $PY scripts/bench_mask.py --engines cached_cpp toolgrammar_cpp $NOLAZY toolgrammar_cpp_eager toolgrammar_cpp@prewarm=false $XG1 \
      $REF --tokenizers gpt2 llama3 --tools $MASK_TOOLS --traces 20 --repeats "$REPEATS" --out "$OUT/mask_json.jsonl"
}
mask_python() {      # Python reference engines, with and without context expansion
  $PY scripts/bench_mask.py --engines cached cached_noexp toolgrammar $REF --tokenizers gpt2 llama3 \
      --tools demo bfcl:multiple:32 --traces 20 --repeats 3 --out "$OUT/mask_python.jsonl"
}
mask_naive() {       # vocabulary-wide checking: seconds per mask, so few traces and one run
  $PY scripts/bench_mask.py --engines naive $REF --tokenizers gpt2 llama3 --tools demo bfcl:multiple:32 \
      --traces 3 --out "$OUT/mask_naive.jsonl"
}
mask_tags() {
  $PY scripts/bench_mask.py --format tags --engines cached_cpp toolgrammar_cpp toolgrammar_cpp_eager $XG1 $REF \
      --tokenizers gpt2 llama3 --tools demo bfcl:multiple:32 --traces 20 --repeats "$REPEATS" --out "$OUT/mask_tags.jsonl"
}
mask_dispatch() {    # dispatch ablation: same traces, grammar without name -> arguments dispatch
  $PY scripts/bench_mask.py --format undispatched --engines cached_cpp $XG1 $REF --tokenizers gpt2 llama3 \
      --tools demo synthetic:16:nested:medium bfcl:multiple:32 --traces 20 --repeats "$REPEATS" \
      --out "$OUT/mask_undispatched.jsonl"
  $PY scripts/bench_mask.py --engines cached_cpp $XG1 $REF --tokenizers gpt2 llama3 \
      --tools demo synthetic:16:nested:medium bfcl:multiple:32 --traces 20 --repeats "$REPEATS" \
      --out "$OUT/mask_dispatched.jsonl"
}
mask_external() {    # other constrained-decoding engines: different JSON language, so no bit-exact check
  [ -n "$EXTERNAL" ] || { echo "EXTERNAL is empty"; return 0; }
  # every cell in its own process, so an engine that cannot compile a tool set becomes a row
  $PY scripts/bench_mask.py --engines $EXTERNAL cached_cpp toolgrammar_cpp toolgrammar_cpp_eager $XG1 --tokenizers gpt2 llama3 \
      --tools demo synthetic:16:nested:medium bfcl:multiple:32 --traces 20 --repeats "${EXT_REPEATS:-3}" --compile-timeout 120 \
      --out "$OUT/mask_external.jsonl"
}

# ---------------------------------------------------------------- request streams (RQ2, RQ3)
STREAM_ENGINES="cached_cpp toolgrammar_cpp_eager $NOLAZY toolgrammar_cpp $XG1 xgrammar@max_threads=2 xgrammar@max_threads=4 xgrammar llguidance"
stream_main() {      # scaling with the number of tools
  $PY scripts/bench_compile.py --tokenizer gpt2 --engines $STREAM_ENGINES --n-tools 1 4 16 32 64 128 \
      --overlap medium --complexity nested --mode static dynamic disjoint --repeats "$REPEATS" --out "$OUT/stream_main.jsonl"
}
stream_grid() {      # the proposal's grid: complexity x overlap
  $PY scripts/bench_compile.py --tokenizer gpt2 --engines cached_cpp toolgrammar_cpp_eager $NOLAZY toolgrammar_cpp $XG1 xgrammar@max_threads=2 llguidance \
      --n-tools 1 4 16 32 --overlap low medium high --complexity simple nested enum --mode static dynamic disjoint \
      --repeats 3 --out "$OUT/stream_grid.jsonl"
}
stream_ablation() {  # one mechanism off at a time
  $PY scripts/bench_compile.py --tokenizer gpt2 \
      --engines toolgrammar_cpp $NOLAZY toolgrammar_cpp@widen_follow=false toolgrammar_cpp@tool_cache_size=0 \
                toolgrammar_cpp@grammar_cache_size=0 toolgrammar_cpp@prewarm=false \
                toolgrammar_cpp@lazy_tools=false,tool_cache_size=0 toolgrammar_cpp@lazy_tools=false,widen_follow=false \
                toolgrammar_cpp_eager cached_cpp \
      --n-tools 4 32 --overlap low medium high --complexity nested --mode static dynamic disjoint \
      --repeats "$REPEATS" --out "$OUT/stream_ablation.jsonl"
  $PY scripts/bench_compile.py --tokenizer gpt2 --engines toolgrammar toolgrammar_eager --n-tools 4 32 --overlap medium \
      --complexity nested --mode static dynamic --repeats 3 --out "$OUT/stream_python.jsonl"
}
stream_llama3() {
  $PY scripts/bench_compile.py --tokenizer llama3 --engines $STREAM_ENGINES --n-tools 4 32 --overlap medium \
      --complexity nested --mode static dynamic disjoint --repeats "$REPEATS" --out "$OUT/stream_llama3.jsonl"
}
stream_bfcl() {      # real tool sets: every BFCL live_multiple request in a shuffled order, and pooled tools
  for tk in gpt2 llama3; do
    $PY scripts/bench_compile.py --tokenizer $tk --engines cached_cpp toolgrammar_cpp_eager $NOLAZY toolgrammar_cpp $XG1 xgrammar@max_threads=2 llguidance \
        --workload bfcl:live_multiple --mode native --requests "$BFCL_REQUESTS" --repeats 3 --out "$OUT/stream_bfcl.jsonl"
  done
  $PY scripts/bench_compile.py --tokenizer gpt2 --engines cached_cpp $NOLAZY toolgrammar_cpp $XG1 xgrammar@max_threads=2 llguidance \
      --workload bfcl:multiple+live_multiple+simple+parallel_multiple --mode dynamic disjoint --n-tools 4 32 --requests 10 \
      --repeats "$REPEATS" --out "$OUT/stream_bfcl_pool.jsonl"
}
stream_threads() {   # XGrammar compile threads
  $PY scripts/bench_compile.py --tokenizer gpt2 \
      --engines $XG1 xgrammar@max_threads=2 xgrammar@max_threads=4 xgrammar@max_threads=8 xgrammar@max_threads=16 toolgrammar_cpp \
      --n-tools 4 32 128 --overlap medium --complexity nested --mode static dynamic --repeats "$REPEATS" \
      --out "$OUT/stream_threads.jsonl"
}
stream_xgr_main() {  # XGrammar from upstream main, with and without its own JIT compilation
  [ -n "${XGR_MAIN_PY:-}" ] || { echo "XGR_MAIN_PY not set"; return 0; }
  "$XGR_MAIN_PY" scripts/bench_compile.py --tokenizer gpt2 --engines $XG1 xgrammar@max_threads=2 xgrammar@max_threads=1,jit=true \
      --n-tools 1 4 16 32 64 128 --overlap medium --complexity nested --mode static dynamic disjoint --repeats "$REPEATS" \
      --out "$OUT/stream_xgr_main.jsonl"
  "$XGR_MAIN_PY" -c "from importlib.metadata import version; print(version('xgrammar'))" > "$OUT/xgr_main_version.txt"
}
stream_verify() {    # same streams, every mask compared with XGrammar (results are not timings)
  $PY scripts/bench_compile.py --tokenizer gpt2 $REF --engines cached_cpp toolgrammar_cpp_eager $NOLAZY toolgrammar_cpp toolgrammar \
      --n-tools 4 32 --overlap low high --complexity simple nested enum --mode static dynamic disjoint --requests 6 \
      --out "$OUT/stream_verify.jsonl"
  $PY scripts/bench_compile.py --tokenizer gpt2 $REF --engines toolgrammar_cpp $NOLAZY --workload bfcl:live_multiple \
      --mode native --requests "$BFCL_REQUESTS" --out "$OUT/stream_verify.jsonl"
  $PY scripts/bench_compile.py --tokenizer llama3 $REF --engines toolgrammar_cpp toolgrammar_cpp_eager --n-tools 4 32 \
      --overlap medium --complexity nested --mode dynamic disjoint --requests 6 --out "$OUT/stream_verify.jsonl"
}
timed_calls() {      # the same streams with every grammar call timed: what "compile + masks" leaves out
  $PY scripts/check_timed_calls.py > "$OUT/timed_calls.txt"
}

# ---------------------------------------------------------------- memory on one basis
memory() {
  M="cached_cpp toolgrammar_cpp $NOLAZY toolgrammar_cpp_eager $XG1 llguidance"
  $PY scripts/bench_memory.py --tokenizer gpt2 --engines $M --n-tools 4 32 128 --mode static dynamic --repeats 3 --out "$OUT/memory.jsonl"
  $PY scripts/bench_memory.py --tokenizer llama3 --engines $M --n-tools 32 --mode static dynamic --repeats 3 --out "$OUT/memory.jsonl"
  $PY scripts/bench_memory.py --tokenizer gpt2 --engines $M --workload bfcl:live_multiple --mode native --n-tools 0 \
      --requests "$BFCL_REQUESTS" --repeats 3 --out "$OUT/memory.jsonl"
}

# ---------------------------------------------------------------- compile profile
profile() {
  for mode in static dynamic disjoint; do
    for n in 4 32; do
      $PY scripts/profile_compile.py --n-tools $n --mode $mode --engines toolgrammar_cpp $NOLAZY toolgrammar_cpp_eager \
          toolgrammar_cpp@lazy_tools=false,tool_cache_size=0 --repeats "$REPEATS" --out "$OUT/profile.jsonl"
    done
  done
  $PY scripts/profile_compile.py --tokenizer llama3 --n-tools 32 --mode dynamic --engines toolgrammar_cpp $NOLAZY toolgrammar_cpp_eager \
      --repeats "$REPEATS" --out "$OUT/profile.jsonl"
}

# ---------------------------------------------------------------- before the compile-time optimizations
before() {
  [ -n "${BEFORE:-}" ] || { echo "BEFORE not set"; return 0; }
  # the benchmark scripts of this version, importing the engine of the old checkout
  export TOOLGRAMMAR_ROOT="$BEFORE"
  $PY scripts/bench_compile.py --tokenizer gpt2 --engines cached_cpp toolgrammar_cpp_eager toolgrammar_cpp --n-tools 1 4 16 32 64 128 \
      --overlap medium --complexity nested --mode static dynamic disjoint --repeats "$REPEATS" --out "$OUT/before_stream_main.jsonl"
  $PY scripts/bench_compile.py --tokenizer llama3 --engines cached_cpp toolgrammar_cpp_eager toolgrammar_cpp --n-tools 4 32 \
      --overlap medium --complexity nested --mode static dynamic disjoint --repeats "$REPEATS" --out "$OUT/before_stream_llama3.jsonl"
  $PY scripts/bench_mask.py --engines cached_cpp toolgrammar_cpp toolgrammar_cpp_eager --check-against $XG1 \
      --tokenizers gpt2 llama3 --tools $MASK_TOOLS --traces 20 --repeats "$REPEATS" --out "$OUT/before_mask_json.jsonl"
  for mode in static dynamic disjoint; do
    $PY scripts/profile_compile.py --n-tools 32 --mode $mode --engines toolgrammar_cpp toolgrammar_cpp_eager \
        --repeats "$REPEATS" --out "$OUT/before_profile.jsonl"
  done
  unset TOOLGRAMMAR_ROOT
  git -C "$BEFORE" describe --always > "$OUT/before_commit.txt"
  # every "before" row must come from the old code
  old=$(cat "$OUT/before_commit.txt")
  for f in before_stream_main before_stream_llama3 before_profile; do
    if grep -v "\"commit\": \"$old" "$OUT/$f.jsonl" | grep -q commit; then echo "$f.jsonl has rows from another commit"; return 1; fi
  done
}

# ---------------------------------------------------------------- end to end (RQ4)
E2E_ENGINES="none cached_cpp toolgrammar toolgrammar_cpp $NOLAZY toolgrammar_cpp_eager $XG1"
e2e_backbone() {     # e2e_backbone <model> <repeats of the validity workloads>
  local model="$1" f="$OUT/e2e_$1.jsonl" V="${2:-$E2E_REPEATS}"
  # mid-term setting (NumPy mask application), then the C++ paths and overlap
  $PY scripts/bench_e2e.py --model $model --engines $E2E_ENGINES --tools demo --n 8 --apply numpy --repeats "$E2E_REPEATS" --out "$f"
  $PY scripts/bench_e2e.py --model $model --engines cached_cpp toolgrammar_cpp $XG1 --tools demo --n 8 --apply cpp --repeats "$E2E_REPEATS" --out "$f"
  $PY scripts/bench_e2e.py --model $model --engines cached_cpp toolgrammar_cpp $XG1 --tools demo --n 8 --apply argmax --repeats "$E2E_REPEATS" --out "$f"
  $PY scripts/bench_e2e.py --model $model --engines cached_cpp toolgrammar_cpp toolgrammar_cpp@prewarm=false $XG1 --tools demo --n 8 --apply argmax --overlap --repeats "$E2E_REPEATS" --out "$f"
  $PY scripts/bench_e2e.py --model $model --engines toolgrammar_cpp@prewarm=false --tools demo --n 8 --apply argmax --repeats "$E2E_REPEATS" --out "$f"
  # dispatch ablation
  $PY scripts/bench_e2e.py --model $model --grammar undispatched --engines toolgrammar_cpp $XG1 --tools demo --n 8 --apply cpp --repeats "$V" --out "$f"
  # BFCL: each request has its own tools
  $PY scripts/bench_e2e.py --model $model --engines none cached_cpp toolgrammar_cpp $XG1 --tools bfcl:multiple --bfcl-queries --n 20 --apply cpp --repeats "$V" --out "$f"
  $PY scripts/bench_e2e.py --model $model --grammar undispatched --engines toolgrammar_cpp $XG1 --tools bfcl:multiple --bfcl-queries --n 20 --apply cpp --repeats "$V" --out "$f"
  # structural tags: the template opens the call, the model picks the tool
  $PY scripts/bench_e2e.py --model $model --format tags --force-call --engines none toolgrammar_cpp $XG1 \
      toolgrammar_cpp@tag_any_whitespace=false cached_cpp@tag_any_whitespace=false --tools demo --n 8 --apply cpp --repeats "$V" --out "$f"
  $PY scripts/bench_e2e.py --model $model --format tags --engines none toolgrammar_cpp $XG1 --tools demo --n 8 --apply cpp --out "$f"
}
e2e_hf() { e2e_backbone hf; }
# greedy decoding is deterministic, so the validity workloads run once on the slow backbone
e2e_minitorch() { e2e_backbone minitorch 1; }
e2e_naive() {        # vocabulary-wide checking end to end (slow), with and without overlap
  $PY scripts/bench_e2e.py --model minitorch --engines naive --tools demo --n 8 --apply numpy --repeats "$E2E_REPEATS" --out "$OUT/e2e_minitorch.jsonl"
  $PY scripts/bench_e2e.py --model minitorch --engines naive --tools demo --n 8 --apply numpy --overlap --out "$OUT/e2e_minitorch.jsonl"
  $PY scripts/bench_e2e.py --model hf --engines naive --tools demo --n 8 --apply numpy --out "$OUT/e2e_hf.jsonl"
}
step_profile() {     # where a MiniTorch decode step goes
  $PY scripts/profile_step.py > "$OUT/profile_step.txt" 2>&1
}
xgr_upstream() {     # upstream XGrammar with and without our thread-pool patch (measured by recon/ab.sh)
  [ -n "${XGR_AB:-}" ] || { echo "XGR_AB not set"; return 0; }
  mkdir -p "$OUT/xgrammar_upstream" && cp "$XGR_AB"/ab_*.txt "$OUT/xgrammar_upstream/"
}

ALL="mask_json mask_tags mask_dispatch mask_python mask_external stream_main stream_grid stream_ablation stream_llama3
     stream_bfcl stream_threads stream_xgr_main timed_calls memory profile before stream_verify mask_naive
     e2e_hf e2e_minitorch step_profile e2e_naive xgr_upstream"
$PY - <<'EOF' > "$OUT/env.json"
import json
from toolgrammar.eval.sysinfo import system_info
print(json.dumps(system_info(), indent=1))
EOF
for s in ${@:-$ALL}; do stage "$s"; done
echo "all requested stages finished; warnings:"; cat "$OUT/warnings.log" 2>/dev/null || echo "  none"
