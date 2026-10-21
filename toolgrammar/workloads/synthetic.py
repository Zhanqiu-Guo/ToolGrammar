"""Synthetic tool sets with controlled size, complexity and overlap.

Knobs (proposal section 4):

* ``n_tools``     - 1 / 4 / 16 / 32
* ``complexity``  - "simple" (flat primitives), "nested" (sub-objects / arrays),
                    "enum" (enum-heavy)
* ``overlap``     - fraction of each tool's parameters drawn from a shared pool
                    of fragments (low 0.1 / medium 0.5 / high 0.9); this is what
                    the Stage 3 cross-schema cache can exploit.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

OVERLAP_LEVELS = {"low": 0.1, "medium": 0.5, "high": 0.9}

# Fragments that commonly recur across real tools (weather / search / calendar ...).
SHARED_FRAGMENTS: Dict[str, Dict[str, Any]] = {
    "location": {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
                 "required": ["city"]},
    "date": {"type": "string"},
    "unit": {"enum": ["celsius", "fahrenheit"]},
    "limit": {"type": "integer"},
    "query": {"type": "string"},
    "language": {"enum": ["en", "zh", "es", "fr", "de", "ja"]},
    "time_range": {"type": "object", "properties": {"start": {"type": "string"}, "end": {"type": "string"}},
                   "required": ["start", "end"]},
    "verbose": {"type": "boolean"},
}


def _random_param(rng: random.Random, complexity: str, depth: int = 0) -> Dict[str, Any]:
    if complexity == "enum" and rng.random() < 0.7:
        return {"enum": [f"opt_{rng.randrange(1000)}" for _ in range(rng.randint(3, 12))]}
    if complexity == "nested" and depth < 2 and rng.random() < 0.4:
        if rng.random() < 0.5:
            return {"type": "array", "items": _random_param(rng, complexity, depth + 1)}
        props = {f"f{i}": _random_param(rng, complexity, depth + 1) for i in range(rng.randint(2, 4))}
        return {"type": "object", "properties": props, "required": list(props)}
    return {"type": rng.choice(["string", "integer", "number", "boolean"])}


def make_tool(rng: random.Random, idx: int, complexity: str = "simple", overlap: float = 0.5,
              n_params: int = 4) -> Dict[str, Any]:
    props: Dict[str, Any] = {}
    shared = list(SHARED_FRAGMENTS)
    rng.shuffle(shared)
    for i in range(n_params):
        if shared and rng.random() < overlap:
            name = shared.pop()
            props[name] = SHARED_FRAGMENTS[name]
        else:
            props[f"param_{idx}_{i}"] = _random_param(rng, complexity)
    required = [k for k in props if rng.random() < 0.7] or [next(iter(props))]
    return {
        "name": f"tool_{idx}",
        "description": f"Synthetic tool {idx}",
        "parameters": {"type": "object", "properties": props, "required": required},
    }


def make_toolset(n_tools: int, complexity: str = "simple", overlap: str | float = "medium",
                 n_params: int = 4, seed: int = 0) -> List[Dict[str, Any]]:
    ov = OVERLAP_LEVELS.get(overlap, overlap) if isinstance(overlap, str) else overlap
    rng = random.Random(seed)
    return [make_tool(rng, i, complexity, float(ov), n_params) for i in range(n_tools)]
