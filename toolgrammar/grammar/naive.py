"""Stage 1 / configuration (2): naive per-token grammar matching.

``schema_to_grammar`` compiles the schema into the grammar IR; at every step
``NaiveMatcher`` checks *every* vocabulary token individually by running its
bytes through a copy of the current parser state. Stop tokens are allowed only
when the grammar can terminate; special / empty tokens are never allowed.

This is both the performance baseline for Stage 2 and its correctness oracle:
the adaptive cache must produce bit-identical masks.
"""
from __future__ import annotations

import time
from typing import List

import numpy as np

from .base import CompiledGrammar, GrammarEngine, GrammarMatcher, Schema
from .bitmask import bitmask_from_bool
from .json_schema import schema_to_grammar
from .parser import ACCEPT, Parser
from .tokenizer_info import TokenizerInfo


class NaiveMatcher(GrammarMatcher):
    def __init__(self, parser: Parser, tokenizer_info: TokenizerInfo):
        self.parser = parser
        self.tokenizer_info = tokenizer_info
        self.vocab = tokenizer_info.decoded_vocab
        self.stop = set(tokenizer_info.stop_token_ids)
        self.special = set(tokenizer_info.special_token_ids)
        self.reset()

    def reset(self) -> None:
        self.state = self.parser.initial_state()
        self.history: List = []
        self.terminated = False

    def allowed_tokens(self) -> np.ndarray:
        V = len(self.vocab)
        allowed = np.zeros(V, dtype=bool)
        if self.terminated:
            return allowed
        state, step_bytes = self.state, self.parser.step_bytes
        can_stop = ACCEPT in state
        for i, data in enumerate(self.vocab):
            if i in self.stop:
                allowed[i] = can_stop
            elif data and i not in self.special:
                allowed[i] = step_bytes(state, data) is not None
        return allowed

    def fill_next_token_bitmask(self, bitmask: np.ndarray) -> None:
        packed = bitmask_from_bool(self.allowed_tokens())
        if bitmask.ndim == 2:
            bitmask[0, :] = packed
        else:
            bitmask[:] = packed

    def accept_token(self, token_id: int) -> bool:
        if self.terminated:
            return False
        if token_id in self.stop:
            if ACCEPT not in self.state:
                return False
            self.history.append(self.state)
            self.terminated = True
            return True
        data = self.vocab[token_id]
        if not data or token_id in self.special:
            return False
        nxt = self.parser.step_bytes(self.state, data)
        if nxt is None:
            return False
        self.history.append(self.state)
        self.state = nxt
        return True

    def is_terminated(self) -> bool:
        return self.terminated

    @property
    def n_configs(self) -> int:
        """Parser configurations alive (grammar nondeterminism, e.g. undecided anyOf branches)."""
        return len(self.state)

    def rollback(self, num_tokens: int) -> None:
        for _ in range(num_tokens):
            self.state = self.history.pop()
            self.terminated = False


class NaiveEngine(GrammarEngine):
    name = "naive"

    def __init__(self, tokenizer_info: TokenizerInfo, any_whitespace: bool = False, tag_any_whitespace: bool = True):
        """``tag_any_whitespace``: whitespace mode of the argument JSON inside structural tags.
        True is XGrammar's structural-tag format; False uses the compact separators of JSON mode."""
        super().__init__(tokenizer_info)
        self.any_whitespace = any_whitespace
        self.tag_any_whitespace = tag_any_whitespace

    def compile_json_schema(self, schema: Schema) -> CompiledGrammar:
        import json

        t = time.perf_counter()
        grammar = schema_to_grammar(json.loads(schema) if isinstance(schema, str) else schema,
                                    any_whitespace=self.any_whitespace)
        parser = Parser(grammar)
        return CompiledGrammar(parser, time.perf_counter() - t)

    def compile_tool_tags(self, tools) -> CompiledGrammar:
        from .ir import Grammar
        from .structural_tag import build_tag_grammar

        t = time.perf_counter()
        g = Grammar()
        g.root = build_tag_grammar(g, tools, any_whitespace=self.tag_any_whitespace)[0]
        return CompiledGrammar(Parser(g), time.perf_counter() - t)

    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        return NaiveMatcher(compiled.payload, self.tokenizer_info)
