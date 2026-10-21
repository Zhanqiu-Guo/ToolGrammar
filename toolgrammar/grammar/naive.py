"""Stage 1 / configuration (2): naive per-token grammar matching.

Plan
----
1. ``json_schema.schema_to_grammar`` compiles the schema subset into the
   grammar IR (``ir.py``).
2. ``NaiveMatcher`` keeps a pushdown-automaton / parser state. For every step
   it loops over *all* ``vocab_size`` tokens, feeds each token's bytes
   (``tokenizer_info.decoded_vocab[i]``) through a *copy* of the state, and sets
   the bit if no byte is rejected.
3. ``accept_token`` advances the real state with the chosen token's bytes;
   stop tokens are allowed only when the grammar can terminate.

This is the correctness baseline for Stage 2: the adaptive cache must produce
bit-identical masks (see ``tests/test_engine_conformance.py``).
"""
from __future__ import annotations

import numpy as np

from .base import CompiledGrammar, GrammarEngine, GrammarMatcher, Schema


class NaiveMatcher(GrammarMatcher):
    def __init__(self, grammar, tokenizer_info):
        self.grammar = grammar
        self.tokenizer_info = tokenizer_info

    def fill_next_token_bitmask(self, bitmask: np.ndarray) -> None:
        raise NotImplementedError("Stage 1: vocabulary-wide check against a copied parser state")

    def accept_token(self, token_id: int) -> bool:
        raise NotImplementedError

    def is_terminated(self) -> bool:
        raise NotImplementedError


class NaiveEngine(GrammarEngine):
    name = "naive"

    def compile_json_schema(self, schema: Schema) -> CompiledGrammar:
        raise NotImplementedError("Stage 1: toolgrammar.grammar.json_schema.schema_to_grammar")

    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        return NaiveMatcher(compiled.payload, self.tokenizer_info)
