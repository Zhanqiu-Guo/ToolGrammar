from .base import CompiledGrammar, GrammarEngine, GrammarMatcher
from .bitmask import allocate_bitmask, apply_bitmask_inplace, bitmask_from_bool, bitmask_to_bool, masked_argmax
from .tokenizer_info import TokenizerInfo

ENGINES = {
    "xgrammar": "toolgrammar.grammar.xgrammar_backend:XGrammarEngine",  # official baseline
    "naive": "toolgrammar.grammar.naive:NaiveEngine",                     # config (2), Stage 1
    "cached": "toolgrammar.grammar.cached:CachedEngine",                  # config (3), Stage 2
    "cached_lazy": "toolgrammar.grammar.cached:LazyCachedEngine",         # Stage 2 ablation: no precompute
    "cached_noexp": "toolgrammar.grammar.cached:NoExpansionCachedEngine", # Stage 2 ablation: no context expansion
    "toolgrammar": "toolgrammar.grammar.dispatch:ToolGrammarEngine",      # config (4), Stage 3
    "toolgrammar_eager": "toolgrammar.grammar.dispatch:EagerToolGrammarEngine",  # Stage 3 ablation: no JIT
    # C++ core (./compile_core.sh); same algorithms, Python engines are the reference
    "cached_cpp": "toolgrammar.grammar.cpp:CppCachedEngine",
    "toolgrammar_cpp": "toolgrammar.grammar.cpp:CppToolGrammarEngine",
    "toolgrammar_cpp_eager": "toolgrammar.grammar.cpp:CppEagerToolGrammarEngine",
    # other constrained-decoding engines (optional packages, see external_backends.py)
    "llguidance": "toolgrammar.grammar.external_backends:LLGuidanceEngine",
    "outlines": "toolgrammar.grammar.external_backends:OutlinesEngine",
    "lmfe": "toolgrammar.grammar.external_backends:LMFEEngine",
}

# Engines with their own JSON language: their masks are not bit-comparable with XGrammar's, so
# they are excluded from differential tests and from --check-against.
EXTERNAL_ENGINES = frozenset({"llguidance", "outlines", "lmfe"})


def parse_engine_spec(spec: str):
    """``name`` or ``name@key=value,key=value`` -> (name, kwargs).

    Values are parsed as int, float, bool (``true`` / ``false``) or left as strings, so a
    benchmark can select a variant of an engine without a registry entry of its own, e.g.
    ``xgrammar@max_threads=1`` or ``toolgrammar_cpp@widen_follow=false``.
    """
    name, _, opts = spec.partition("@")
    kwargs = {}
    for item in filter(None, opts.split(",")):
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"engine option {item!r} in {spec!r} is not key=value")
        low = value.lower()
        if low in ("true", "false"):
            kwargs[key] = low == "true"
        else:
            for cast in (int, float):
                try:
                    kwargs[key] = cast(value)
                    break
                except ValueError:
                    pass
            else:
                kwargs[key] = value
    return name, kwargs


def get_engine(spec: str, tokenizer_info: TokenizerInfo, **kwargs) -> GrammarEngine:
    import importlib

    name, spec_kwargs = parse_engine_spec(spec)
    module, cls = ENGINES[name].split(":")
    return getattr(importlib.import_module(module), cls)(tokenizer_info, **{**spec_kwargs, **kwargs})


__all__ = [
    "CompiledGrammar", "GrammarEngine", "GrammarMatcher", "TokenizerInfo", "ENGINES", "EXTERNAL_ENGINES",
    "get_engine", "parse_engine_spec",
    "allocate_bitmask", "apply_bitmask_inplace", "bitmask_from_bool", "bitmask_to_bool", "masked_argmax",
]
