"""Stage 2 adaptive token-mask cache: internal invariants (masks vs XGrammar are
covered by test_engine_conformance.py)."""
import gc

import numpy as np
import pytest
from transformers import AutoTokenizer

from toolgrammar.grammar import TokenizerInfo, get_engine, vocab_trie
from toolgrammar.grammar.vocab_trie import get_trie
from toolgrammar.workloads import load_demo_tools


@pytest.fixture(scope="module")
def info():
    return TokenizerInfo.from_huggingface(AutoTokenizer.from_pretrained("gpt2"))


def test_trie_ranges(info):
    trie = get_trie(info)
    excluded = set(info.special_token_ids) | set(info.stop_token_ids)
    expected = sorted(i for i, b in enumerate(info.decoded_vocab) if b and i not in excluded)
    assert sorted(trie.order.tolist()) == expected
    # tokens under a child node share its first byte
    for b, child in list(trie.root.children.items())[:20]:
        assert all(info.decoded_vocab[t][0] == b for t in trie.order[child.lo:child.hi])


def test_trie_cache_released_with_tokenizer_info():
    # the cache is keyed by id(); a stale entry would hand a later TokenizerInfo at the
    # same address another tokenizer's trie
    small = TokenizerInfo([b"a", b"ab", b"b", b""], [3], [3])
    key = id(small)
    assert get_trie(small).order.tolist() == [0, 1, 2]
    assert key in vocab_trie._CACHE
    del small
    gc.collect()
    assert key not in vocab_trie._CACHE


def test_entries_partition_vocab(info):
    engine = get_engine("cached", info)
    compiled = engine.compile_tool_calls(load_demo_tools())
    _, cache = compiled.payload
    trie = cache.trie
    n = len(trie.order)
    for e in cache.entries.values():
        k = len(e.ids)
        n_rej = k if not e.stores_accepted else n - e.n_accepted - len(e.ctx_dep)
        assert e.n_accepted + n_rej + len(e.ctx_dep) == n
        assert k <= n // 2 + len(e.ctx_dep)              # adaptive: the shorter list is stored
        assert not set(e.ctx_dep.tolist()) & (set(e.ids.tolist()) if not e.stores_accepted else set())


def test_lazy_equals_eager(info):
    tools = load_demo_tools()
    eager, lazy = get_engine("cached", info), get_engine("cached_lazy", info)
    ce, cl = eager.compile_tool_calls(tools), lazy.compile_tool_calls(tools)
    assert len(cl.payload[1].entries) == 0
    me, ml = eager.matcher(ce), lazy.matcher(cl)
    tok = AutoTokenizer.from_pretrained("gpt2")
    for t in tok.encode('{"name": "web_search", "arguments": {"query": "x"}}') + [50256]:
        assert np.array_equal(me.allowed_tokens(), ml.allowed_tokens())
        assert me.accept_token(t) and ml.accept_token(t)
    assert me.is_terminated() and 0 < len(cl.payload[1].entries) < len(ce.payload[1].entries)
