"""Shared helpers for scripts/: model / engine / tool-set construction."""
from __future__ import annotations

from typing import Any, Dict, List


def build_model(kind: str = "minitorch", device: str = "cuda", fused: bool = True, model_name: str = "gpt2"):
    if kind == "minitorch":
        from toolgrammar.model import load_gpt2

        return load_gpt2(model_name, device, use_fused_kernel=fused and device == "cuda")
    if kind == "hf":
        from toolgrammar.model.hf_reference import HFGPT2

        return HFGPT2(model_name, device)
    raise ValueError(kind)


def load_tools(spec: str) -> List[Dict[str, Any]]:
    """``demo`` | ``bfcl:<category>[:<n>]`` | ``synthetic:<n>[:<complexity>[:<overlap>]]``"""
    from toolgrammar import workloads

    kind, *args = spec.split(":")
    if kind == "demo":
        return workloads.load_demo_tools()
    if kind == "bfcl":
        tools = list(workloads.bfcl_tools(args[0] if args else "multiple"))
        return tools[: int(args[1])] if len(args) > 1 else tools
    if kind == "synthetic":
        n = int(args[0]) if args else 4
        return workloads.make_toolset(n, *(args[1:3]))
    raise ValueError(spec)
