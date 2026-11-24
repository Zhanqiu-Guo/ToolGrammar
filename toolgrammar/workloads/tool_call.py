"""Tool definitions -> schema of a single tool call.

Tools use the OpenAI / BFCL function format::

    {"name": "get_weather", "description": "...", "parameters": {<JSON Schema>}}

A tool call is serialized as ``{"name": "<tool>", "arguments": {...}}``.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List

# BFCL uses Python-flavoured type names.
_BFCL_TYPES = {"dict": "object", "float": "number", "tuple": "array", "int": "integer",
               "str": "string", "bool": "boolean", "list": "array"}
_DROP_KEYS = {"optional", "default", "description", "format", "examples", "title",
              # value constraints: outside the supported subset (see grammar/json_schema.py)
              "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
              "pattern", "minLength", "maxLength", "minItems", "maxItems", "uniqueItems"}


def normalize_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a BFCL-style parameter schema into standard JSON Schema.

    Drops documentation-only keys and closes objects (no additional properties).
    """
    s = {k: v for k, v in schema.items() if k not in _DROP_KEYS}
    t = s.get("type")
    if t == "any":
        s.pop("type")
    elif isinstance(t, str):
        s["type"] = _BFCL_TYPES.get(t, t)
    if "properties" in s:
        s["properties"] = {name: normalize_schema(p) for name, p in s["properties"].items()}
        s.setdefault("type", "object")
    if s.get("type") == "object":
        s.setdefault("properties", {})
        s["additionalProperties"] = False
    if isinstance(s.get("items"), dict):
        s["items"] = normalize_schema(s["items"])
    for key in ("anyOf", "oneOf"):
        if key in s:
            s[key] = [normalize_schema(x) for x in s[key]]
    return s


class NormalizedTool(dict):
    """A tool whose parameter schema is already standard JSON Schema (the result of
    ``normalize_tool``). It is shared, not copied: treat it as read-only."""


def normalize_tool(tool: Dict[str, Any]) -> Dict[str, Any]:
    """Standard-format copy of ``tool``. A tool that is already normalized is returned as is, so a
    caller that normalizes its tools once pays nothing here afterwards."""
    if isinstance(tool, NormalizedTool):
        return tool
    out = NormalizedTool(copy.deepcopy(tool))
    out["parameters"] = normalize_schema(tool.get("parameters") or {"type": "object", "properties": {}})
    return out


def normalize_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize a tool list once. The benchmarks do this before any timed region: converting the
    BFCL dialect is workload preparation, not work of a grammar engine, and an engine that
    received raw tools would otherwise be charged for it on every request."""
    return [normalize_tool(t) for t in tools]


def tool_call_schema(tools: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Schema accepting exactly one call to any of ``tools`` (static, non-dispatched)."""
    alts = []
    for tool in tools:
        tool = normalize_tool(tool)
        alts.append({
            "type": "object",
            "properties": {"name": {"const": tool["name"]}, "arguments": tool["parameters"]},
            "required": ["name", "arguments"],
            "additionalProperties": False,
        })
    return alts[0] if len(alts) == 1 else {"anyOf": alts}


def undispatched_tool_call_schema(tools: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Ablation (no dispatch): ``name`` and ``arguments`` are not tied together.

    Accepts every correct call, but also calls whose arguments belong to another
    tool, and the parser must keep every tool's argument grammar alive.
    """
    tools = [normalize_tool(t) for t in tools]
    args = [t["parameters"] for t in tools]
    return {
        "type": "object",
        "properties": {"name": {"enum": [t["name"] for t in tools]},
                       "arguments": args[0] if len(args) == 1 else {"anyOf": args}},
        "required": ["name", "arguments"],
        "additionalProperties": False,
    }
