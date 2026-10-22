"""Engine-agnostic interfaces.

Every configuration in the evaluation plan (naive / XGrammar-style cache /
full ToolGrammar / official XGrammar) implements the same two classes, so the
decoding loop, benchmarks and differential tests never special-case an engine:

* ``GrammarEngine``  - per tokenizer; compiles schemas, owns caches.
* ``GrammarMatcher`` - per request; tracks parser state, fills the next-token
  bitmask (layout: :mod:`toolgrammar.grammar.bitmask`) and accepts tokens.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Union

import numpy as np

from .tokenizer_info import TokenizerInfo

Schema = Union[Dict[str, Any], str]


class GrammarMatcher(ABC):
    @abstractmethod
    def fill_next_token_bitmask(self, bitmask: np.ndarray) -> None:
        """Write the set of tokens allowed next into ``bitmask`` (int32[ceil(V/32)])."""

    @abstractmethod
    def accept_token(self, token_id: int) -> bool:
        """Advance the parser state; return False (and leave state unchanged) if invalid."""

    @abstractmethod
    def is_terminated(self) -> bool:
        """True once the grammar is complete and a stop token has been accepted."""

    def reset(self) -> None:
        raise NotImplementedError

    def rollback(self, num_tokens: int) -> None:
        raise NotImplementedError


class CompiledGrammar:
    """Opaque handle returned by ``GrammarEngine.compile_*``."""

    def __init__(self, payload: Any, compile_s: float = 0.0):
        self.payload = payload
        self.compile_s = compile_s


class GrammarEngine(ABC):
    name: str = "base"

    def __init__(self, tokenizer_info: TokenizerInfo):
        self.tokenizer_info = tokenizer_info

    @property
    def vocab_size(self) -> int:
        return self.tokenizer_info.vocab_size

    @abstractmethod
    def compile_json_schema(self, schema: Schema) -> CompiledGrammar:
        ...

    def compile_tool_calls(self, tools: List[Dict[str, Any]]) -> CompiledGrammar:
        """Grammar for one tool call ``{"name": ..., "arguments": {...}}`` over ``tools``.

        Default: a single static ``anyOf`` schema (what configurations 2 and 3
        use). Stage 3 overrides this with TagDispatch + lazy per-tool grammars.
        """
        from toolgrammar.workloads.tool_call import tool_call_schema

        return self.compile_json_schema(tool_call_schema(tools))

    def compile_tool_tags(self, tools: List[Dict[str, Any]]) -> CompiledGrammar:
        """Free text with tool calls as structural tags (``<function=NAME>{args}</function>``).

        See ``toolgrammar.grammar.structural_tag`` for the exact format.
        """
        raise NotImplementedError(f"{self.name}: structural tags not supported")

    @abstractmethod
    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        ...

    def stats(self) -> Dict[str, Any]:
        """Cache hit rates, memory, etc. for reporting."""
        return {}

    @staticmethod
    def _schema_str(schema: Schema) -> str:
        return schema if isinstance(schema, str) else json.dumps(schema)
