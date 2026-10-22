"""Aggregate repeated benchmark rows (jsonl) into mean ± std per configuration.

    python scripts/summarize.py results/<run>/compile.jsonl --keys engine mode overlap complexity n_tools \
        --metrics warm_first_mask_ms cold_first_mask_ms warm_store_hit_rate
"""
import argparse
import json
from collections import OrderedDict

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--keys", nargs="+", required=True)
    p.add_argument("--metrics", nargs="+", required=True)
    p.add_argument("--where", nargs="*", default=[], help="filters key=value")
    p.add_argument("--json", action="store_true", help="print aggregated rows as jsonl instead of markdown")
    args = p.parse_args()
    filt = dict(w.split("=", 1) for w in args.where)
    groups = OrderedDict()
    for line in open(args.path):
        r = json.loads(line)
        if any(str(r.get(k)) != v for k, v in filt.items()):
            continue
        groups.setdefault(tuple(r.get(k) for k in args.keys), []).append(r)
    if not args.json:
        print("| " + " | ".join(args.keys + args.metrics) + " | n |")
        print("|" + "---|" * (len(args.keys) + len(args.metrics) + 1))
    for key, rows in groups.items():
        agg = {}
        for m in args.metrics:
            v = np.array([r[m] for r in rows if r.get(m) is not None], dtype=float)
            v = v[~np.isnan(v)]
            agg[m] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0) if len(v) else (float("nan"), 0.0)
        if args.json:
            print(json.dumps({**dict(zip(args.keys, key)), **{m: {"mean": a, "std": s} for m, (a, s) in agg.items()},
                              "n": len(rows)}))
        else:
            cells = [f"{a:.3g} ± {s:.2g}" for a, s in agg.values()]
            print("| " + " | ".join(map(str, key)) + " | " + " | ".join(cells) + f" | {len(rows)} |")


if __name__ == "__main__":
    main()
