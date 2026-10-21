"""Berkeley Function Calling Leaderboard (BFCL v3) loader."""
from __future__ import annotations

import json
from typing import Any, Dict, Iterator, List

REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
CATEGORIES = ["simple", "multiple", "parallel", "parallel_multiple",
              "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]


def load_bfcl(category: str = "multiple") -> List[Dict[str, Any]]:
    """Return BFCL examples: ``{"id", "question": [[{role, content}]], "function": [tools]}``."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, f"BFCL_v3_{category}.json", repo_type="dataset")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def bfcl_tools(category: str = "multiple") -> Iterator[Dict[str, Any]]:
    """All distinct tool definitions in a category (deduplicated by name)."""
    seen = set()
    for ex in load_bfcl(category):
        for tool in ex["function"]:
            if tool["name"] not in seen:
                seen.add(tool["name"])
                yield tool


def user_query(example: Dict[str, Any]) -> str:
    turns = example["question"][0]
    return next(m["content"] for m in reversed(turns) if m["role"] == "user")
