"""Byte trie over the vocabulary (built once per tokenizer).

Tokens are numbered in lexicographic (= DFS) order, so the tokens below any
trie node form a contiguous range ``[lo, hi)`` of ``order``. This lets a whole
subtree be classified in O(1) when a prefix is rejected.
"""
from __future__ import annotations

import weakref
from typing import Dict, List

import numpy as np

from .tokenizer_info import TokenizerInfo


class TrieNode:
    __slots__ = ("children", "tokens", "lo", "hi")

    def __init__(self):
        self.children: Dict[int, "TrieNode"] = {}
        self.tokens: List[int] = []     # token ids whose bytes end exactly here
        self.lo = self.hi = 0           # subtree range in VocabTrie.order


class VocabTrie:
    def __init__(self, tokenizer_info: TokenizerInfo):
        excluded = set(tokenizer_info.special_token_ids) | set(tokenizer_info.stop_token_ids)
        self.root = TrieNode()
        for tid, data in enumerate(tokenizer_info.decoded_vocab):
            if not data or tid in excluded:
                continue
            node = self.root
            for b in data:
                node = node.children.setdefault(b, TrieNode())
            node.tokens.append(tid)
        order: List[int] = []
        self.n_nodes = 0
        stack = [(self.root, False)]
        while stack:                                    # iterative post-order numbering
            node, done = stack.pop()
            if done:
                node.hi = len(order)
                continue
            self.n_nodes += 1
            node.lo = len(order)
            order.extend(node.tokens)
            stack.append((node, True))
            for b in sorted(node.children, reverse=True):
                stack.append((node.children[b], False))
        self.order = np.asarray(order, dtype=np.int32)  # matchable tokens, DFS order
        self.universe = np.zeros(tokenizer_info.vocab_size, dtype=bool)
        self.universe[self.order] = True


_CACHE: Dict[int, VocabTrie] = {}


def get_trie(tokenizer_info: TokenizerInfo) -> VocabTrie:
    # Keyed by id(); the entry is dropped when the TokenizerInfo is freed, so a new
    # one allocated at the same address never gets another tokenizer's trie.
    key = id(tokenizer_info)
    if key not in _CACHE:
        _CACHE[key] = VocabTrie(tokenizer_info)
        weakref.finalize(tokenizer_info, _CACHE.pop, key, None)
    return _CACHE[key]
