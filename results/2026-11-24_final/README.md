# Final evaluation (2026-11-24)

Every number, table and figure of the final report (`reports/final/main.pdf`) and of the poster
is generated from the rows in this directory.

| | |
|---|---|
| Machine | AMD Ryzen 7 9800X3D 8-Core Processor (16 logical CPUs), NVIDIA GeForce RTX 5080, Ubuntu under WSL2 (`env.json`) |
| Code under test | commit `563e750`, run from a frozen checkout; later commits only change `scripts/make_tables.py`, `scripts/make_figures.py`, the report and the docs |
| Baselines | `xgrammar` 0.2.8 (pip), XGrammar development branch `0.2.10.dev4+g3fe39321a` (`xgr_main_version.txt`), llguidance 1.9.1, outlines-core 0.2.14, lm-format-enforcer 0.11.3 |
| Pre-optimization engine | commit `260619a` (`before_*.jsonl`, measured with the current benchmark scripts through `TOOLGRAMMAR_ROOT`) |
| Repeats | 5 for the CPU benchmarks (different seeds), 3 shuffled orders of the BFCL stream, 3 for end to end, 1 for the naive engine and for the validity workloads on the MiniTorch backbone (greedy decoding is deterministic) |

This is the third complete run of `scripts/run_final.sh` on that day, and the only one the report
uses. The first run did not freeze the Python garbage collector before timing (see below). The
second run charged the baselines for work of the harness: the default
`GrammarEngine.compile_tool_calls` rebuilt `tool_call_schema(tools)` on every request, which
converts the BFCL dialect and costs about 0.72 ms at 32 tools. XGrammar, llguidance and Stage 2 paid
it inside the timed region, and our Stage 3 engines skipped it through their per-tool cache. In
this run every tool list is converted once, before any timed region, and every engine receives
the same standard JSON Schema. The rows of the second run are in the git history (commit
`f77e030`).

The raw rows, `env.json` and `before_commit.txt` record each commit under the hash it had on our
machine when the run was made. The commit messages of this repository were edited afterwards,
which changed the hashes and not the code. The recorded `bdc02ca` is commit `563e750`, `a22ead4`
is `260619a`, and `655d509` in `results/2026-11-24_first_run/env.json` is `101eead`. The trees of
these commits are identical to the ones that were measured.

## Reproduce

```bash
OUT=results/<run> scripts/run_final.sh          # all stages; resumable, about two hours
python scripts/make_tables.py results/<run> --out reports/final/gen \
    --first-run results/2026-11-24_first_run --show
python scripts/make_figures.py results/<run> --out reports/final/figs
reports/final/build.sh
```

`BEFORE=<checkout of 260619a>` adds the before/after stages, `XGR_MAIN_PY=<python with an XGrammar
development build>` the JIT rows, and `XGR_AB=<directory with ab_*.txt>` copies the measurements of
upstream XGrammar with and without our thread-pool patch (`xgrammar_upstream/`).

## How the numbers were measured

- All engines receive the tool definitions as standard JSON Schema without documentation keys and
  without value constraints (bounds, patterns), which our schema subset does not cover.
- Mask benchmarks replay tokenized valid calls without a model. Every mask of our engines is
  compared bit for bit with XGrammar while it is timed (358,518 steps; the rows of XGrammar itself
  pass through the same check and are not counted), and a
  separate pass repeats the request streams with the same check (154,689 steps,
  `stream_verify.jsonl`). llguidance, Outlines and lm-format-enforcer generate their own JSON
  layout, so the requirement for them is that they accept our valid calls. lm-format-enforcer
  rejected 11 of 120 traces and llguidance 6 of the 1053 BFCL calls.
- A request stream sends 10 requests to a fresh engine. The grammar time of a request is its
  compilation plus all masks of one call. Tool sets are the same in every request (static),
  sampled from a pool of twice their size (dynamic), or made of tools no earlier request
  contained (disjoint). Warm numbers are means over requests 2 to 10. The BFCL stream is the
  1053 requests of the BFCL `live_multiple` category in three shuffled orders.
- The grammar time counts the compilation and the mask calls. Matcher construction and
  `accept_token` are not counted. `scripts/check_timed_calls.py` times them too
  (`timed_calls.txt`): they add less than 0.11 ms per request for every engine, and every lazy
  build of our engine is triggered inside a mask call, so the deferred work is in the reported
  time.
- Our engines are single-threaded. In the stream experiments XGrammar is reported with one
  compile thread and at the best of 1, 2, 4 and 8 threads for each configuration (its default of
  8 threads is slower than one thread on warm caches on this machine, see `stream_threads.jsonl`
  and `xgrammar_upstream/`). The other experiments use one thread.
- Memory is `RssAnon` of a fresh process per cell, with the request stream materialized before
  the baseline is read.
- Before each timed cell the benchmark collects garbage and calls `gc.freeze()`, for every engine.
  In the first run, without this step, 16 of 50,142 requests of our C++ engines and 1 of
  22,056 requests of single-threaded XGrammar and llguidance contained a full collection of the
  Python heap (49 to 78 ms each, unrelated to the engine). The stream rows of that run are kept
  in `results/2026-11-24_first_run/`; no other number of the report comes from it.
- The end-to-end stages ran in the evening, after a restart of the machine, and their first
  minutes coincided with another program on the GPU. The PyTorch stage (forward pass up to 4.3 ms,
  against 3.2 to 3.6 ms when undisturbed) and the first command of the MiniTorch stage (forward
  pass up to 122 ms in its first two repetitions, against 101 to 113 ms) were
  therefore repeated in full with the same commands, and only the repeated rows are in this
  directory. In the repeated PyTorch stage, repetition 0 of the lazy engine with NumPy
  application contains one mask call of 8.7 ms (`fill_ms_max`; below 0.5 ms in every other
  repetition), which raises its mean grammar time per step from 46.3 to 53.9 us. That row is
  kept as measured.
- Each stage waits for a 1-minute load average below 0.6 before it starts. The run produced no warning, and the CPU calibration stored with the rows stays within 1.63 to 1.83 ms.

## Results

Mask latency on a grammar of 32 BFCL tools (`mask_json.jsonl`, `mask_python.jsonl`,
`mask_naive.jsonl`, `mask_external.jsonl`). The first four number columns are the GPT-2
vocabulary, the last four the Llama-3 vocabulary.

```
                              compile ms  p50 us  mean us   p99 us  compile ms  p50 us  mean us     p99 us
Naive (Python)                      1.60  12,573   75,780  610,349        2.37  50,379  220,143  1,180,942
Cached (Python)                      234    12.2     22.0     80.8         326    23.6     65.9        510
Stage 2 (C++)                       8.96    0.79     1.23     4.43        21.3    0.93     2.83       20.3
ToolGrammar, no JIT                 6.31    0.81     1.28     4.27        6.23    1.00     3.64       29.7
ToolGrammar, eager grammars         4.85    0.85     2.60     63.5        5.07    1.08     4.83       50.6
ToolGrammar                         0.93    0.83     6.74      217        1.06    1.10     15.5        246
XGrammar 0.2.8                      16.3    0.65     1.50     13.6        20.9    0.87     2.79       16.0
llguidance                          2.64    6.62     9.66     49.3        3.75    7.86     11.6       53.3
llguidance, full masks              2.79    2.77     3.67     19.6        3.85    3.58     4.92       26.5
Outlines                           2,527    0.28     3.25     35.3       8,605    0.41     9.71        121
lm-format-enforcer                  1.69    77.4    1,302   10,119        2.08   1,084    4,649     34,091
```

Grammar time per request in ms with 32 tools (`stream_main.jsonl`, `stream_llama3.jsonl`,
`stream_bfcl.jsonl`, `stream_xgr_main.jsonl`). `cold` is the first request on a fresh engine, in
full.

```
                               cold    static  dynamic  disjoint  Llama-3 dyn.  BFCL stream
ToolGrammar                    1.11      0.58     0.76      1.11          1.14         0.25
                              eager  grammars     7.17      0.32          2.32         7.12
                                 no       JIT     9.85      0.22          2.65         9.74
Stage 2 (C++)                  13.7      11.2     11.2      11.6          18.5         3.96
XGrammar, 1 thread             22.9      0.19     12.3      19.4          13.1         0.48
                               best   threads     10.1      0.19          10.3         14.1
                              main,       JIT     39.8      5.57          40.0         42.0
llguidance                     4.56      4.05     4.01      4.16          4.38         0.96
```

Ablations with 32 tools, GPT-2 vocabulary, in ms (`stream_ablation.jsonl`). `slowest mask` is the
slowest mask of a warm request of new tools.

```
                                  static  dynamic  disjoint  cold  slowest mask
ToolGrammar                         0.57     0.74      1.08  1.13          0.36
without lazy tool grammars          0.31     2.34      7.33  7.23          0.12
without per-tool compile cache      1.06     1.05      1.08  1.17          0.36
without FOLLOW widening             0.89     1.22      1.72  3.08          1.01
without whole-grammar cache         0.74     0.75      1.08  1.15          0.36
without string prewarm              0.74     0.87      1.17  2.70          0.47
without JIT (all eager)             0.22     2.63      9.79  9.36         0.008
without sharing (Stage 2)           11.1     11.1      11.4  11.4         0.009
```

Engine construction time and anonymous resident memory in MB, GPT-2 vocabulary (`memory.jsonl`).
The last four columns are the growth over a stream.

```
                              init ms  engine MB  static 32  dynamic 32  dynamic 128  BFCL
ToolGrammar                      23.5       11.1       1.46        2.54         5.60  51.1
                                eager   grammars       23.1        11.1         2.71  5.88
                                   no        JIT       22.9        11.1         4.00  10.5
Stage 2 (C++)                    20.3       10.9       4.41        4.54         15.7  1.75
XGrammar 0.2.8                   14.5       4.08       3.35        18.6         73.7  81.4
llguidance                        301       44.6       0.14        0.18         0.15  0.32
```

End-to-end decoding of 8 requests over 4 tools with greedy GPT-2 (`e2e_hf.jsonl`,
`e2e_minitorch.jsonl`). The first three number columns are the PyTorch backbone, the last three
the MiniTorch backbone; `us/step` is the grammar time per decode step (mask, application and
accept) and `%` its share of the step. The rows from `C++ apply` on use the C++ mask application.

```
                               valid    tok/s  us/step     %  tok/s  us/step     %
Unconstrained                    0/8      306      n/a   n/a   9.41      n/a   n/a
Naive (Python)                   7/8     7.20  132,932  97.4   4.14  133,776  56.4
Stage 2 (C++)                    7/8      301     44.1  1.36   9.43     53.3  0.05
ToolGrammar (Python)             7/8      285      224  6.51   9.51      232  0.22
ToolGrammar                      7/8      299     53.9  1.64   9.45     56.1  0.05
XGrammar 0.2.8                   7/8      301     46.9  1.44   9.38     65.3  0.06
ToolGrammar, C++ apply           7/8      304     21.0  0.65   9.22     36.0  0.03
                              masked   argmax      7/8   304   23.3     0.72  9.43
                                 and  overlap      7/8   303   20.0     0.62  9.33
XGrammar, the same               7/8      301     22.8  0.70   9.40     33.8  0.03
```

Other results quoted in the report: the profile of a request before and after the compile-time
optimizations (`before_profile.jsonl`, `profile.jsonl`), the hit rates of the mask store
(`stream_grid.jsonl`), XGrammar by thread count (`stream_threads.jsonl`), structural tags
(`mask_tags.jsonl`), dispatch against no dispatch (`mask_dispatched.jsonl`,
`mask_undispatched.jsonl`), and the profile of one MiniTorch decode step (`profile_step.txt`:
374 CUDA operations per step).

## Limits of these measurements

- One machine, Linux inside WSL2. We measured XGrammar's multi-threaded compilation only there.
- GPT-2 is not trained for tool calling. The validity rates test the constraint mechanism.
- The naive engine was measured on three traces and in one run, because one mask takes tens to
  hundreds of milliseconds.
- The JIT mode of the XGrammar development branch was run with its defaults on one thread and not
  tuned.
