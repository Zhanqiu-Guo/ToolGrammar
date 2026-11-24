"""Other constrained-decoding engines behind the ToolGrammar interface (baselines).

* ``llguidance`` - Rust engine of Guidance: derivative-based lexer + Earley parser; masks are
  computed on the fly over a token trie, nothing is precomputed per grammar.
* ``outlines``   - ``outlines-core``, the Rust core of Outlines: JSON Schema -> regex -> DFA ->
  index (DFA state -> allowed tokens) built over the whole vocabulary at compile time.
* ``lmfe``       - ``lm-format-enforcer`` (pure Python): character-level parser walked together
  with a token prefix tree at run time.

None of them generates XGrammar's JSON language (whitespace, escapes and number rules differ, and
llguidance additionally forces the canonical tokenization of forced text), so their masks are NOT
bit-comparable with ours and must never be diffed against XGrammar (``--check-against``). What has
to hold instead: every token of a replayed valid trace is allowed and accepted, the stop token is
allowed exactly when the call is complete, and special tokens are never allowed
(``tests/test_external_backends.py``).

The packages are optional and imported lazily inside the engine classes.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np

from .base import CompiledGrammar, GrammarEngine, GrammarMatcher, Schema
from .tokenizer_info import TokenizerInfo


class _PointerCache:
    """Raw address of the caller's bitmask, cached per array.

    All three engines can write a packed int32 mask (XGrammar's layout) straight into foreign
    memory. Taking ``ndarray.ctypes.data`` costs about a microsecond, so it is done once per array,
    as the XGrammar adapter does with its torch view.
    """

    def __init__(self):
        self._entry = (None, 0)

    def address(self, bitmask: np.ndarray) -> int:
        arr, ptr = self._entry
        if arr is not bitmask:
            if bitmask.dtype != np.int32 or not bitmask.flags.c_contiguous:
                raise ValueError("bitmask must be a C-contiguous int32 array")
            ptr = bitmask.ctypes.data
            self._entry = (bitmask, ptr)
        return ptr


# ----------------------------------------------------------------------------------------------
# llguidance
# ----------------------------------------------------------------------------------------------

class LLGuidanceMatcher(GrammarMatcher):
    def __init__(self, matcher, stop_token_ids):
        self._m = matcher
        self._stop = frozenset(stop_token_ids)
        self._done = False
        self._ptr = _PointerCache()

    def fill_next_token_bitmask(self, bitmask: np.ndarray) -> None:
        # llguidance's own mask is already one bit per token in uint32 words: no conversion
        self._m.unsafe_compute_mask_ptr(self._ptr.address(bitmask), bitmask.nbytes)

    def accept_token(self, token_id: int) -> bool:
        if self._done:
            return False
        if token_id in self._stop:
            # the stop token is not part of the grammar: allowed iff the parser is accepting
            self._done = self._m.is_accepting()
            return self._done
        # try_consume_tokens validates first; consume_token would leave the matcher in a
        # permanent error state on an invalid token
        return self._m.try_consume_tokens([int(token_id)]) == 1

    def is_terminated(self) -> bool:
        return self._done

    def reset(self) -> None:
        self._m.reset()
        self._done = False

    def rollback(self, num_tokens: int) -> None:
        if num_tokens > 0 and self._done:
            self._done = False
            num_tokens -= 1
        if num_tokens > 0:
            self._m.rollback(num_tokens)


class LLGuidanceEngine(GrammarEngine):
    """llguidance (``pip install llguidance``).

    * Vocabulary: ``llguidance.hf.from_tokenizer`` (its official Hugging Face route), loaded from
      ``TokenizerInfo.name``. Its ``TokenizerWrapper`` route would take our byte vocabulary, but
      then every tokenization of forced text is a Python callback inside the mask computation.
      ``vocab_mismatches()`` checks that the resulting token bytes equal ours.
    * JSON layout: ``item_separator=", "``, ``key_separator=": "``, ``whitespace_flexible=False``,
      i.e. the layout of XGrammar's ``any_whitespace=False`` (llguidance's default allows any
      whitespace inside the object).
    * ``forcing=True`` (llguidance's default): where the grammar forces text, the mask contains
      only the next token of the canonical tokenization of that text. ``forcing=False`` sets the
      grammar option ``no_forcing`` and returns every token the grammar allows; those masks are
      XGrammar's minus a few string tokens (raw DEL, ``\\/``, part of the ``\\uXXXX`` escapes).
    * ``fresh=False``: one matcher is built per compiled grammar and ``deep_copy()``-ed per
      request; the copies share the lazily built lexer automaton. ``fresh=True`` builds a new
      ``LLMatcher`` per request (what vLLM does), so each request starts with a cold lexer.
    * Threads: one matcher computes its mask on the calling thread. llguidance's thread pool
      (``LLExecutor``) only parallelizes over a batch of matchers and is not used.
    """
    name = "llguidance"

    JSON_OPTIONS = {"item_separator": ", ", "key_separator": ": ", "whitespace_flexible": False}

    def __init__(self, tokenizer_info: TokenizerInfo, forcing: bool = True, fresh: bool = False,
                 hf_tokenizer=None):
        super().__init__(tokenizer_info)
        import llguidance
        import llguidance.hf

        self._llg = llguidance
        self.forcing = bool(forcing)
        self.fresh = bool(fresh)
        if hf_tokenizer is None:
            if not tokenizer_info.name:
                raise ValueError("llguidance needs the Hugging Face tokenizer (TokenizerInfo.name or hf_tokenizer=)")
            from transformers import AutoTokenizer

            hf_tokenizer = AutoTokenizer.from_pretrained(tokenizer_info.name)
        t = time.perf_counter()
        self.ll_tokenizer = llguidance.hf.from_tokenizer(
            hf_tokenizer, n_vocab=tokenizer_info.vocab_size, eos_token=list(tokenizer_info.stop_token_ids))
        self.tokenizer_init_s = time.perf_counter() - t
        self._matcher_init_s: List[float] = []

    def vocab_mismatches(self) -> List[int]:
        """Token ids whose bytes or special flag differ from ``TokenizerInfo`` (expected: only a
        token that is the single byte 0xFF, which llguidance reserves as its special-token marker)."""
        tok, special = self.ll_tokenizer, set(self.tokenizer_info.special_token_ids)
        return [i for i, b in enumerate(self.tokenizer_info.decoded_vocab)
                if tok.is_special_token(i) != (i in special) or (i not in special and tok.decode_bytes([i]) != b)]

    def _new_matcher(self, grammar: str):
        m = self._llg.LLMatcher(self.ll_tokenizer, grammar)
        if m.is_error():
            raise ValueError(f"llguidance rejected the grammar: {m.get_error()}")
        return m

    def compile_json_schema(self, schema: Schema) -> CompiledGrammar:
        t = time.perf_counter()
        schema = json.loads(schema) if isinstance(schema, str) else schema
        if self.forcing:
            grammar = self._llg.LLMatcher.grammar_from_json_schema(schema, overrides=self.JSON_OPTIONS)
        else:
            grammar = ('%llguidance {"no_forcing": true}\nstart: %json '
                       + json.dumps({**schema, "x-guidance": self.JSON_OPTIONS}))
        template = self._new_matcher(grammar)
        return CompiledGrammar((grammar, template), time.perf_counter() - t)

    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        grammar, template = compiled.payload
        if self.fresh:
            t = time.perf_counter()
            m = self._new_matcher(grammar)
            self._matcher_init_s.append(time.perf_counter() - t)
        else:
            m = template.deep_copy()
        return LLGuidanceMatcher(m, self.tokenizer_info.stop_token_ids)

    def stats(self) -> Dict[str, Any]:
        out = {"llg_tokenizer_init_ms": self.tokenizer_init_s * 1e3}
        if self._matcher_init_s:      # per-request parser construction, not part of the mask time
            out["llg_matcher_init_us_mean"] = float(np.mean(self._matcher_init_s) * 1e6)
        return out


# ----------------------------------------------------------------------------------------------
# outlines-core
# ----------------------------------------------------------------------------------------------

class OutlinesMatcher(GrammarMatcher):
    def __init__(self, guide, stop_token_id: int):
        self._g = guide
        self._stop = stop_token_id
        self._done = False
        self._ptr = _PointerCache()

    def fill_next_token_bitmask(self, bitmask: np.ndarray) -> None:
        # the Guide clears the buffer and sets one bit per allowed token of its DFA state:
        # the mask is written in our layout, no conversion
        self._g.write_mask_into(self._ptr.address(bitmask), bitmask.size, 4)

    def accept_token(self, token_id: int) -> bool:
        if self._done:
            return False
        if token_id == self._stop:
            # Index.next_state() has no transition for EOS: allowed iff the DFA state is final
            self._done = self._g.is_finished()
            return self._done
        try:
            self._g.advance(int(token_id), False)
        except ValueError:            # no transition; the Guide state is unchanged
            return False
        return True

    def is_terminated(self) -> bool:
        return self._done

    def reset(self) -> None:
        self._g.reset()
        self._done = False

    def rollback(self, num_tokens: int) -> None:
        if num_tokens > 0 and self._done:
            self._done = False
            num_tokens -= 1
        if num_tokens > 0:
            self._g.rollback_state(num_tokens)     # the Guide keeps the last 32 states


class OutlinesEngine(GrammarEngine):
    """outlines-core (``pip install outlines-core``).

    * Vocabulary: ``Vocabulary(eos, {token bytes: [ids]})`` built from ``TokenizerInfo.decoded_vocab``;
      special tokens are left out, so they can never be allowed. Only one EOS id is supported
      (``stop_token_ids[0]``).
    * Compile: ``build_regex_from_schema`` then ``Index(regex, vocabulary)``, which determinizes
      the regex and walks every vocabulary token from every DFA state. Single-threaded (the crate
      has no thread pool).
    * JSON layout: outlines' default whitespace pattern ``[ ]?`` (an optional space wherever JSON
      allows whitespace), a superset of our ``", "`` / ``": "`` layout. One pattern is used for
      every position, so the exact XGrammar layout cannot be configured.
    * Strings accept no ``\\uXXXX`` escapes and no raw U+007F-U+009F.
    * Untyped values (``{}``) are refused: outlines-core 0.2.14 joins the alternatives of "any
      value" without grouping them, so ``{"v": <any>}`` compiles to ``{"v": true|false`` *or* a bare
      ``null`` / number / string / ..., which is not the schema's language.
    """
    name = "outlines"
    _TYPED = ("type", "enum", "const", "anyOf", "oneOf", "allOf", "$ref", "properties")

    def __init__(self, tokenizer_info: TokenizerInfo, whitespace_pattern: str | None = None):
        super().__init__(tokenizer_info)
        import outlines_core
        from outlines_core.json_schema import build_regex_from_schema

        self._oc = outlines_core
        self._build_regex = build_regex_from_schema
        self.whitespace_pattern = whitespace_pattern
        t = time.perf_counter()
        special = set(tokenizer_info.special_token_ids)
        tokens: Dict[bytes, List[int]] = {}
        for i, b in enumerate(tokenizer_info.decoded_vocab):
            if b and i not in special:
                tokens.setdefault(b, []).append(i)
        self.stop_token_id = tokenizer_info.stop_token_ids[0]
        self.vocabulary = outlines_core.Vocabulary(self.stop_token_id, tokens)
        self.vocab_init_s = time.perf_counter() - t
        self._regex_chars = 0

    @classmethod
    def _has_untyped(cls, schema: Any) -> bool:
        if not isinstance(schema, dict):
            return False
        if not any(k in schema for k in cls._TYPED):
            return True
        subs = list(schema.get("properties", {}).values()) + [schema.get("items")]
        subs += [x for k in ("anyOf", "oneOf", "allOf") for x in schema.get(k, [])]
        return any(cls._has_untyped(x) for x in subs)

    def compile_json_schema(self, schema: Schema) -> CompiledGrammar:
        if self._has_untyped(json.loads(schema) if isinstance(schema, str) else schema):
            raise NotImplementedError("outlines: untyped values are mis-compiled by outlines-core (see class docstring)")
        t = time.perf_counter()
        regex = self._build_regex(self._schema_str(schema), self.whitespace_pattern)
        index = self._oc.Index(regex, self.vocabulary)
        self._regex_chars = len(regex)
        return CompiledGrammar(index, time.perf_counter() - t)

    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        return OutlinesMatcher(self._oc.Guide(compiled.payload), self.stop_token_id)

    def stats(self) -> Dict[str, Any]:
        return {"outlines_vocab_init_ms": self.vocab_init_s * 1e3, "outlines_regex_chars": self._regex_chars}


# ----------------------------------------------------------------------------------------------
# lm-format-enforcer
# ----------------------------------------------------------------------------------------------

class LMFEMatcher(GrammarMatcher):
    def __init__(self, enforcer, stop_token_ids, engine: "LMFEEngine"):
        self._e = enforcer
        self._stop = frozenset(stop_token_ids)
        self._engine = engine
        self._seq: List[int] = []
        self._allowed = None
        self._done = False

    def _allowed_tokens(self):
        # LMFE is keyed by the whole token sequence and advances its character-level parser inside
        # this call, so the mask time of step t includes consuming the token of step t-1
        if self._allowed is None:
            self._allowed = self._e.get_allowed_tokens(self._seq)
        return self._allowed

    def fill_next_token_bitmask(self, bitmask: np.ndarray) -> None:
        allowed = self._allowed_tokens()
        t = time.perf_counter()
        # with use_bitmask=True LMFE returns a torch int32 tensor in our layout: one small copy
        np.copyto(bitmask.reshape(-1), allowed.allowed_tokens.numpy())
        self._engine.convert_s += time.perf_counter() - t
        self._engine.convert_n += 1

    def accept_token(self, token_id: int) -> bool:
        if self._done or not bool(self._allowed_tokens().is_token_allowed(int(token_id))):
            return False
        if token_id in self._stop:
            self._done = True
        else:
            self._seq.append(int(token_id))
            self._allowed = None
        return True

    def is_terminated(self) -> bool:
        return self._done

    def reset(self) -> None:
        self._seq, self._allowed, self._done = [], None, False

    def rollback(self, num_tokens: int) -> None:
        if num_tokens > 0 and self._done:
            self._done = False
            num_tokens -= 1
        if num_tokens > 0:
            del self._seq[-num_tokens:]
            self._allowed = None


class LMFEEngine(GrammarEngine):
    """lm-format-enforcer (``pip install lm-format-enforcer``; pure Python).

    * Vocabulary: LMFE works on decoded strings, not bytes. ``TokenEnforcerTokenizerData`` is built
      from ``TokenizerInfo.decoded_vocab`` decoded as UTF-8 with replacement characters (what its
      transformers integration gets from ``tokenizer.decode``), without our special tokens; the
      decoder joins our token bytes. No token is flagged as a word start, as its integration
      finds for byte-level BPE.
    * Compile: only ``JsonSchemaParser(schema)``; the per-tokenizer prefix tree is built in
      ``__init__`` (seconds). Each request gets its own ``TokenEnforcer``, as in vLLM.
    * JSON layout: any whitespace (up to 12 in a row) and any key order are allowed.
    * Mask: ``use_bitmask=True`` gives a torch int32 tensor in our layout; the copy into the
      caller's array is timed separately (``lmfe_convert_us_mean``).
    """
    name = "lmfe"

    def __init__(self, tokenizer_info: TokenizerInfo):
        super().__init__(tokenizer_info)
        import lmformatenforcer
        from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData

        self._lmfe = lmformatenforcer
        vocab, special = tokenizer_info.decoded_vocab, set(tokenizer_info.special_token_ids)

        def decode(tokens: List[int]) -> str:
            return b"".join(vocab[t] for t in tokens).decode("utf-8", errors="replace").rstrip("�")

        t = time.perf_counter()
        regular = [(i, b.decode("utf-8", errors="replace"), False)
                   for i, b in enumerate(vocab) if b and i not in special]
        self.tokenizer_data = TokenEnforcerTokenizerData(
            regular, decode, list(tokenizer_info.stop_token_ids), True, tokenizer_info.vocab_size)
        self.tokenizer_init_s = time.perf_counter() - t
        self.convert_s, self.convert_n = 0.0, 0

    def compile_json_schema(self, schema: Schema) -> CompiledGrammar:
        t = time.perf_counter()
        schema = json.loads(schema) if isinstance(schema, str) else schema
        self._lmfe.JsonSchemaParser(schema)          # validates the schema; matchers build their own
        return CompiledGrammar(schema, time.perf_counter() - t)

    def matcher(self, compiled: CompiledGrammar) -> GrammarMatcher:
        enforcer = self._lmfe.TokenEnforcer(self.tokenizer_data, self._lmfe.JsonSchemaParser(compiled.payload))
        return LMFEMatcher(enforcer, self.tokenizer_info.stop_token_ids, self)

    def stats(self) -> Dict[str, Any]:
        return {"lmfe_tokenizer_init_ms": self.tokenizer_init_s * 1e3,
                "lmfe_convert_us_mean": self.convert_s / max(1, self.convert_n) * 1e6}
