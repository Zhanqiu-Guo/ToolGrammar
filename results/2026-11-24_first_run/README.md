# First evaluation run (2026-11-24), kept for one statement in the report

This run used the same script as `results/2026-11-24_final/` but did not yet freeze the Python
garbage collector before each timed cell. A few requests of every engine that allocates Python
objects then contain a full collection of the process heap (49 to 78 ms). The run was repeated
with `gc.freeze()` and only the repeated run is used for the results.

Only the request-stream rows are kept here, compressed, because the report states how many
requests were affected. `scripts/make_tables.py --first-run results/2026-11-24_first_run` counts
them (`gcOursSlow`, `gcOursRequests`, `gcOthersSlow`, `gcOthersRequests` in
`reports/final/gen/numbers.tex`).
