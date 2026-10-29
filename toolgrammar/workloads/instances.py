"""Random schema-valid JSON instances, serialized like the grammar output.

Used to build *replay traces* for engine microbenchmarks and differential
tests: tokenizing a valid instance gives a token sequence the grammar must
accept, independent of any model.
"""
from __future__ import annotations

import json
import random
from typing import Any, Dict

WORDS = ["Pittsburgh", "Tokyo", "meeting", "report", "hello world", "2026-11-04", "New York",
         'say "hi"', "back\\slash", "tab\tchar", "line\nbreak", "café", "北京", "emoji 🙂"]

SEPARATORS = (", ", ": ")  # matches XGrammar any_whitespace=False


def random_instance(schema: Dict[str, Any], rng: random.Random, depth: int = 0) -> Any:
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return rng.choice(schema["enum"])
    for key in ("anyOf", "oneOf"):
        if key in schema:
            return random_instance(rng.choice(schema[key]), rng, depth)
    t = schema.get("type")
    if isinstance(t, list):
        t = rng.choice(t)
    if t == "object" or "properties" in schema or "additionalProperties" in schema:
        required = set(schema.get("required", []))
        return {k: random_instance(v, rng, depth + 1)
                for k, v in schema.get("properties", {}).items()
                if k in required or rng.random() < 0.5}
    if t == "array":
        items = schema.get("items", {"type": "string"})
        return [random_instance(items, rng, depth + 1) for _ in range(rng.randint(0, 3))]
    if t == "string":
        return rng.choice(WORDS)
    if t == "integer":
        return rng.choice([0, 7, -3, 42, 2026, 123456])
    if t == "number":
        return rng.choice([0.5, -1.25, 3.14159, 100, 2.5e-3])
    if t == "boolean":
        return rng.random() < 0.5
    if t == "null":
        return None
    return rng.choice(WORDS)  # untyped ("any")


def dumps(obj: Any) -> str:
    return json.dumps(obj, separators=SEPARATORS, ensure_ascii=False)


FREE_TEXT = ["Sure, let me check. ", "", "Calling a tool: ", "<func", "a < b ", "<<", "<function", "\n",
             "done. ", "x<f", "tags like </function> are just text here. ", "日本語 "]


def random_tagged_text(tools, rng: random.Random, max_calls: int = 2) -> str:
    """Free text with 0..max_calls ``<function=NAME>{args}</function>`` calls (structural-tag format)."""
    from toolgrammar.workloads.tool_call import normalize_tool

    out = [rng.choice(FREE_TEXT)]
    for _ in range(rng.randint(0, max_calls)):
        tool = normalize_tool(rng.choice(tools))
        out.append(f"<function={tool['name']}>" + dumps(random_instance(tool["parameters"], rng)) + "</function>")
        out.append(rng.choice(FREE_TEXT))
    return "".join(out)
