"""Official XGrammar behind the ToolGrammar interface.

Serves as the comparison baseline and the reference for differential tests.
It is built from *our* ``TokenizerInfo`` (raw byte vocabulary) so that both
engines see exactly the same tokens.
"""
from __future__ import annotations

import time

import numpy as np

from .base import CompiledGrammar, GrammarEngine, GrammarMatcher, Schema
from .tokenizer_info import TokenizerInfo


class XGrammarMatcher(GrammarMatcher):
    def __init__(self, matcher, vocab_size: int):
        import torch

        self._m = matcher
        self._torch = torch
        self.vocab_size = vocab_size
        self._view = (None, None)

    def fill_next_token_bitmask(self, bitmask: np.ndarray) -> None:
        # torch.from_numpy shares memory, so XGrammar writes straight into ``bitmask``. The torch
        # view is cached per array so benchmarks do not charge the wrapping to XGrammar.
        arr, t = self._view
        if arr is not bitmask:
            t = self._torch.from_numpy(bitmask)
            t = t if t.dim() == 2 else t.unsqueeze(0)
            self._view = (bitmask, t)
        self._m.fill_next_token_bitmask(t)

    def accept_token(self, token_id: int) -> bool:
        return self._m.accept_token(int(token_id))

    def is_terminated(self) -> bool:
        return self._m.is_terminated()

    def reset(self) -> None:
        self._m.reset()

    def rollback(self, num_tokens: int) -> None:
        self._m.rollback(num_tokens)


class XGrammarEngine(GrammarEngine):
    name = "xgrammar"

    def __init__(self, tokenizer_info: TokenizerInfo, cache_enabled: bool = True,
                 any_whitespace: bool = False, max_threads: int | None = None, jit: bool = False):
        """``max_threads``: compile threads; ``None`` keeps XGrammar's own default (8 in 0.2.8).

        Our engines compile on one thread, so like-for-like comparisons use ``max_threads=1``
        (engine spec ``xgrammar@max_threads=1``). ``jit=True`` turns on XGrammar's own opt-in JIT
        compilation (``enable_dynamic_compilation``, masks generated on first use), which exists
        from xgrammar 0.2.9 on; with an older release it raises.
        """
        super().__init__(tokenizer_info)
        import xgrammar as xgr

        self._xgr = xgr
        self.xgr_tokenizer_info = xgr.TokenizerInfo(
            tokenizer_info.decoded_vocab,
            vocab_type=xgr.VocabType.RAW,
            vocab_size=tokenizer_info.vocab_size,
            stop_token_ids=tokenizer_info.stop_token_ids,
        )
        options = {} if max_threads is None else {"max_threads": int(max_threads)}
        if jit:
            options["enable_dynamic_compilation"] = True
        self.max_threads, self.jit = max_threads, jit
        self.compiler = xgr.GrammarCompiler(self.xgr_tokenizer_info, cache_enabled=cache_enabled, **options)
        self.any_whitespace = any_whitespace

    def compile_json_schema(self, schema: Schema) -> CompiledGrammar:
        t = time.perf_counter()
        cg = self.compiler.compile_json_schema(self._schema_str(schema), any_whitespace=self.any_whitespace)
        return CompiledGrammar(cg, time.perf_counter() - t)

    def compile_tool_tags(self, tools) -> CompiledGrammar:
        import json

        from toolgrammar.workloads.tool_call import normalize_tool

        from .structural_tag import BEGIN, END, TRIGGER

        t = time.perf_counter()
        tags = [self._xgr.StructuralTagItem(begin=BEGIN.format(name=tool["name"]),
                                            schema=json.dumps(normalize_tool(tool)["parameters"]), end=END)
                for tool in tools]
        cg = self.compiler.compile_structural_tag(tags, [TRIGGER])
        return CompiledGrammar(cg, time.perf_counter() - t)

    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        return XGrammarMatcher(self._xgr.GrammarMatcher(compiled.payload), self.vocab_size)

    def stats(self):
        return {"cache_size_bytes": self.compiler.get_cache_size_bytes()}
