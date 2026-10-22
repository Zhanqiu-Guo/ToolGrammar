from .base import CompiledGrammar, GrammarEngine, GrammarMatcher
from .bitmask import allocate_bitmask, apply_bitmask_inplace, bitmask_from_bool, bitmask_to_bool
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
}


def get_engine(name: str, tokenizer_info: TokenizerInfo, **kwargs) -> GrammarEngine:
    import importlib

    module, cls = ENGINES[name].split(":")
    return getattr(importlib.import_module(module), cls)(tokenizer_info, **kwargs)


__all__ = [
    "CompiledGrammar", "GrammarEngine", "GrammarMatcher", "TokenizerInfo", "ENGINES", "get_engine",
    "allocate_bitmask", "apply_bitmask_inplace", "bitmask_from_bool", "bitmask_to_bool",
]
