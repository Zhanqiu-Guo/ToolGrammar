"""Independent correctness check: parse + validate outputs with ``jsonschema``."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import jsonschema

from toolgrammar.workloads.tool_call import tool_call_schema


def validate_json(text: str, schema: Dict[str, Any]) -> Tuple[bool, str]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        return False, f"json: {e}"
    try:
        jsonschema.validate(obj, schema)
    except jsonschema.ValidationError as e:
        return False, f"schema: {e.message}"
    return True, ""


def validate_tool_call(text: str, tools: List[Dict[str, Any]]) -> Tuple[bool, str]:
    return validate_json(text, tool_call_schema(tools))


def validate_tagged_text(text: str, tools: List[Dict[str, Any]], trigger: str = "<function=",
                         end: str = "</function>") -> Tuple[bool, str, int]:
    """Check free text with ``<function=NAME>{args}</function>`` calls (structural-tag format).

    Returns ``(ok, error, n_calls)``. ``ok`` requires that every occurrence of the trigger starts
    a complete call (name of a known tool, ``>``, JSON arguments valid for that tool's schema,
    closing tag). Free text without any call is ``ok`` with ``n_calls == 0``.
    """
    from toolgrammar.workloads.tool_call import normalize_tool

    by_name = {t["name"]: normalize_tool(t)["parameters"] for t in tools}
    pos, n_calls = 0, 0
    while True:
        start = text.find(trigger, pos)
        if start < 0:
            return True, "", n_calls
        gt = text.find(">", start)
        if gt < 0:
            return False, "unterminated tag name", n_calls
        name = text[start + len(trigger):gt]
        if name not in by_name:
            return False, f"unknown tool {name!r}", n_calls
        # decode the JSON value itself: a string argument may contain the closing tag
        i = gt + 1
        while i < len(text) and text[i] in " \n\r\t":
            i += 1
        try:
            args, i = json.JSONDecoder().raw_decode(text, i)
        except json.JSONDecodeError as e:
            return False, f"{name}: json: {e}", n_calls
        while i < len(text) and text[i] in " \n\r\t":
            i += 1
        if not text.startswith(end, i):
            return False, f"call to {name} is not closed", n_calls
        try:
            jsonschema.validate(args, by_name[name])
        except jsonschema.ValidationError as e:
            return False, f"{name}: schema: {e.message}", n_calls
        n_calls += 1
        pos = i + len(end)
