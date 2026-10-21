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
