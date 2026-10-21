"""Stage 3 / configuration (4): TagDispatch + lazy / cross-schema compilation.

Plan
----
* **TagDispatch**: the output is free text until a trigger tag (e.g.
  ``<tool_call>``) appears; the dispatcher then constrains
  ``{"name": "<one of the tools>", "arguments": `` and, once the name is
  decoded, switches to that tool's argument grammar.
* **Lazy (JIT) compilation**: per-tool argument grammars are compiled the first
  time a tool is selected rather than for the whole tool set up front.
* **Cross-schema cache**: grammar fragments (string, number, enum, common
  sub-objects such as ``location`` / ``date``) are hash-consed by canonical
  form, and their token-mask cache entries are shared across tools and
  requests. Optional extension: LRU vs. compile-cost-aware eviction.

Measure: time-to-first-constrained-token, total compile time, cache hit rate
and memory as #tools (1/4/16/32) and schema overlap vary.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .base import CompiledGrammar
from .cached import CachedEngine


class ToolGrammarEngine(CachedEngine):
    name = "toolgrammar"

    def compile_tool_calls(self, tools: List[Dict[str, Any]]) -> CompiledGrammar:
        raise NotImplementedError("Stage 3: TagDispatch with lazily compiled per-tool grammars")
