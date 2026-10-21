"""Stage 2 / configuration (3): XGrammar-style adaptive token-mask cache.

Plan
----
At compile time, for every automaton position (rule + element + byte offset):

* run each token through the position *in isolation* (empty stack below it);
* tokens that are accepted or rejected without needing to look past the
  current rule are **context-independent**; store them in the cache entry;
* the rest are **context-dependent**; store their ids for runtime checking.

Each entry picks the cheapest storage (accepted list / rejected list /
bitset), as in XGrammar's "adaptive" cache. At runtime ``fill_next_token_bitmask``
merges the cached masks of the current positions and only checks the
context-dependent tokens against the full parser stack. Tokens are sorted
lexicographically so shared prefixes are matched once (prefix-trie walk).

Report: compile time, cache memory, #context-dependent tokens per position.
"""
from __future__ import annotations

from .naive import NaiveEngine


class CachedEngine(NaiveEngine):
    name = "cached"

    def matcher(self, compiled):
        raise NotImplementedError("Stage 2: adaptive token-mask cache")
