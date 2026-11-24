import json
import os
from typing import Any, Dict, List

from .bfcl import bfcl_tools, load_bfcl, user_query
from .prompts import tool_call_prompt
from .synthetic import make_toolset
from .tool_call import (normalize_schema, normalize_tool, normalize_tools, tool_call_schema,
                        undispatched_tool_call_schema)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")


def load_demo_tools() -> List[Dict[str, Any]]:
    with open(os.path.join(DATA_DIR, "tools", "demo_tools.json")) as f:
        return json.load(f)


__all__ = [
    "DATA_DIR", "load_demo_tools", "load_bfcl", "bfcl_tools", "user_query", "make_toolset",
    "normalize_schema", "normalize_tool", "normalize_tools", "tool_call_schema", "tool_call_prompt",
]
