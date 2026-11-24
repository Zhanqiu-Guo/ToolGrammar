# Final evaluation (2026-11-24)

Every number, table and figure of the final report (`reports/final/main.pdf`) and of the poster
is generated from the rows in this directory.

| | |
|---|---|
| Machine | AMD Ryzen 7 9800X3D (16 logical CPUs), NVIDIA RTX 5080, Ubuntu under WSL2 (`env.json`) |
| Code under test | commit `f389505`, run from a frozen checkout; later commits only change `scripts/make_tables.py`, `scripts/make_figures.py`, the report and the docs |
| Baselines | `xgrammar` 0.2.8 (pip), XGrammar development branch `0.2.10.dev4+g3fe39321a` (`xgr_main_version.txt`), llguidance 1.9.1, outlines-core 0.2.14, lm-format-enforcer 0.11.3 |
| Pre-optimization engine | commit `a22ead4` (`before_*.jsonl`, measured with the current benchmark scripts through `TOOLGRAMMAR_ROOT`) |
| Repeats | 5 for the CPU benchmarks (different seeds), 3 for end to end, 1 for the naive engine and for the validity workloads on the MiniTorch backbone (greedy decoding is deterministic) |

## Reproduce

```bash
OUT=results/<run> scripts/run_final.sh          # all stages; resumable, about two hours
python scripts/make_tables.py results/<run> --out reports/final/gen \
    --first-run results/2026-11-24_first_run --show
python scripts/make_figures.py results/<run> --out reports/final/figs
reports/final/build.sh
```

`BEFORE=<checkout of a22ead4>` adds the before/after stages, `XGR_MAIN_PY=<python with an XGrammar
development build>` the JIT rows, and `XGR_AB=<directory with ab_*.txt>` copies the measurements of
upstream XGrammar with and without our thread-pool patch (`xgrammar_upstream/`).

## How the numbers were measured

- Mask benchmarks replay tokenized valid calls without a model. Every mask of our engines and of
  XGrammar is compared bit for bit with XGrammar while it is timed (473,741 steps), and a separate
  pass repeats the request streams with the same check (154,689 steps, `stream_verify.jsonl`).
  llguidance, Outlines and lm-format-enforcer generate their own JSON layout, so the requirement
  for them is that they accept our valid calls. lm-format-enforcer rejected 11 of 120 traces and
  llguidance 6 of the 1,053 BFCL calls.
- A request stream sends 10 requests to a fresh engine. The grammar time of a request is its
  compilation plus all masks of one call. Tool sets are the same in every request (static),
  sampled from a pool of twice their size (dynamic), or made of tools no earlier request
  contained (disjoint). Warm numbers are means over requests 2 to 10. The BFCL stream is the
  1,053 requests of the BFCL `live_multiple` category in three shuffled orders.
- The grammar time counts the compilation and the mask calls. Matcher construction and
  `accept_token` are not counted. `scripts/check_timed_calls.py` times them too
  (`timed_calls.txt`): they add 0.03 to 0.10 ms per request for every engine, and every lazy
  build of our engine is triggered inside a mask call, so the deferred work is in the reported
  time.
- Our engines are single-threaded. XGrammar is reported with one compile thread and at the best
  of 1, 2, 4 and 8 threads for each configuration (its default of 8 threads is slower than one
  thread on warm caches on this machine, see `stream_threads.jsonl` and `xgrammar_upstream/`).
- Memory is `RssAnon` of a fresh process per cell, with the request stream materialized before
  the baseline is read.
- Before each timed cell the benchmark collects garbage and calls `gc.freeze()`, for every engine.
  In a first complete run without this step, 16 of 50,142 requests of our C++ engines and 1 of
  22,056 requests of single-threaded XGrammar and llguidance contained a full collection of the
  Python heap (49 to 78 ms each, unrelated to the engine). The stream rows of that run are kept
  in `results/2026-11-24_first_run/`; no other number of the report comes from it.
- Each stage waits for a 1-minute load average below 0.6 before it starts. The run produced no
  warning, and the CPU calibration stored with the rows stays within 1.63 to 1.84 ms.

## Results

Mask latency on a grammar of 32 BFCL tools (`mask_json.jsonl`, `mask_python.jsonl`,
`mask_naive.jsonl`, `mask_external.jsonl`). The first four number columns are the GPT-2
vocabulary, the last four the Llama-3 vocabulary.

```
                              compile ms  p50 us  mean us   p99 us  compile ms  p50 us  mean us     p99 us
Naive (Python)                      1.63  12,432   74,259  585,015        1.60  50,332  215,196  1,136,210
Cached (Python)                      240    12.6     22.4     86.7         319    23.0     65.3        512
Stage 2 (C++)                       9.13    0.76     1.22     4.46        21.4    1.05     3.02       22.0
ToolGrammar, no JIT                 6.81    0.78     1.25     4.28        6.73    0.96     3.64       28.9
ToolGrammar, eager grammars         5.31    0.84     2.57     63.2        5.71    1.04     4.77       53.1
ToolGrammar                         0.95    0.84     7.10      241        1.10    1.11     15.8        255
XGrammar 0.2.8                      16.3    0.64     1.41     12.9        21.9    0.86     2.74       16.2
llguidance                          2.59    6.30     8.86     39.1        3.70    7.80     11.6       48.7
llguidance, full masks              2.76    2.80     3.70     22.1        5.06    3.57     4.92       25.8
Outlines                           2,530    0.30     3.31     39.1       7,596    0.46     9.66        117
lm-format-enforcer                  1.69    79.3    1,301   10,145        1.88   1,074    4,583     33,743
```

Grammar time per request in ms with 32 tools (`stream_main.jsonl`, `stream_llama3.jsonl`,
`stream_bfcl.jsonl`, `stream_xgr_main.jsonl`). `cold` is the time to the first mask of the first
request on a fresh engine.

```
                               cold    static  dynamic  disjoint  Llama-3 dyn.  BFCL stream
ToolGrammar                    0.57      0.60     0.78      1.08          1.15         0.31
                              eager  grammars     7.90      0.31          2.43         8.12
                                 no       JIT     10.6      0.22          2.78         10.7
Stage 2 (C++)                  14.1      12.0     11.8      12.2          19.8         3.97
XGrammar, 1 thread             23.5      0.92     13.2      19.9          13.7         0.55
                               best   threads     10.7      0.92          10.7         14.5
                              main,       JIT     9.68      6.17          40.4         42.4
llguidance                     4.73      4.78     4.77      4.89          5.12         1.03
```

Ablations with 32 tools, GPT-2 vocabulary, in ms (`stream_ablation.jsonl`). `slowest mask` is the
slowest mask of a warm request of new tools.

```
                                  static  dynamic  disjoint  cold  slowest mask
ToolGrammar                         0.60     0.77      1.07  1.17          0.38
without lazy tool grammars          0.31     2.41      8.26  8.08          0.12
without per-tool compile cache      1.06     1.04      1.08  1.16          0.38
without FOLLOW widening             0.89     1.22      1.69  3.23          1.00
without whole-grammar cache         0.71     0.77      1.08  1.16          0.38
without string prewarm              0.72     0.87      1.19  2.92          0.50
without JIT (all eager)             0.21     2.71      10.5  10.3         0.005
without sharing (Stage 2)           11.7     11.7      12.1  12.7         0.008
```

Engine construction time and anonymous resident memory in MB, GPT-2 vocabulary (`memory.jsonl`).
The last four columns are the growth over a stream.

```
                              init ms  engine MB  static 32  dynamic 32  dynamic 128  BFCL
ToolGrammar                      22.4       11.1       1.50        2.57         5.93  64.7
                                eager   grammars       22.4        11.1         2.79  5.92
                                   no        JIT       20.6        11.1         4.12  10.6
Stage 2 (C++)                    21.3       10.9       4.54        4.67         16.4  1.92
XGrammar 0.2.8                   14.1       4.07       3.41        18.8         74.3  81.4
llguidance                        294       44.4       0.18        0.18         0.16  0.30
```

End-to-end decoding of 8 requests over 4 tools with greedy GPT-2 (`e2e_hf.jsonl`,
`e2e_minitorch.jsonl`). The first three number columns are the PyTorch backbone, the last three
the MiniTorch backbone; `us/step` is the grammar time per decode step and `%` its share of the
step. The rows from `C++ apply` on use the C++ mask application.

```
                               valid    tok/s  us/step     %  tok/s  us/step     %
Unconstrained                    0/8      296       --    --   9.35       --    --
Naive (Python)                   7/8     7.24  132,151  97.4   4.14  132,756  56.1
Stage 2 (C++)                    7/8      297     44.9  1.36   9.40     59.3  0.06
ToolGrammar (Python)             7/8      282      226  6.50   9.40      237  0.23
ToolGrammar                      7/8      295     47.2  1.42   9.35     61.3  0.06
XGrammar 0.2.8                   7/8      298     47.5  1.45   9.31     71.2  0.07
ToolGrammar, C++ apply           7/8      303     21.8  0.67   9.44     36.2  0.03
                              masked   argmax      7/8   300   23.6     0.72  9.35
                                 and  overlap      7/8   297   20.2     0.61  9.27
XGrammar, the same               7/8      298     22.7  0.69   9.26     54.9  0.05
```

Other results quoted in the report: the profile of a request before and after the compile-time
optimizations (`before_profile.jsonl`, `profile.jsonl`), the hit rates of the mask store
(`stream_grid.jsonl`), XGrammar by thread count (`stream_threads.jsonl`), structural tags
(`mask_tags.jsonl`), dispatch against no dispatch (`mask_dispatched.jsonl`,
`mask_undispatched.jsonl`), and the profile of one MiniTorch decode step (`profile_step.txt`:
374 CUDA operations per step).

## Limits of these measurements

- One machine, Linux inside WSL2. The cost of waking a thread is high there, which affects
  XGrammar's multi-threaded compilation more than a native Linux host would.
- GPT-2 is not trained for tool calling. The validity rates test the constraint mechanism.
- The naive engine was measured on three traces and in one run, because one mask takes tens to
  hundreds of milliseconds.
- The JIT mode of the XGrammar development branch was run with its defaults and not tuned.
