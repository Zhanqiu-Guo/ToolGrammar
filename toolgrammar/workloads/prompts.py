"""Prompt construction for a base (non-chat) model such as GPT-2.

GPT-2 is not tuned for tool calling, so we use a short few-shot prompt; the
grammar engine, not the model, is responsible for validity.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

FEW_SHOT = (
    "Tools:\n"
    '{"name": "get_time", "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}}}\n'
    "User: What time is it in Tokyo?\n"
    'Call: {"name": "get_time", "arguments": {"timezone": "Asia/Tokyo"}}\n\n'
)


def _brief(tool: Dict[str, Any]) -> str:
    return json.dumps({"name": tool["name"], "parameters": tool.get("parameters", {})})


def tool_call_prompt(tools: List[Dict[str, Any]], query: str, few_shot: bool = True) -> str:
    lines = [FEW_SHOT if few_shot else "", "Tools:\n"]
    lines += [_brief(t) + "\n" for t in tools]
    lines.append(f"User: {query}\nCall:")
    return "".join(lines)
