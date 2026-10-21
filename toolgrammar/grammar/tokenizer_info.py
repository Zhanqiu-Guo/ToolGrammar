"""Tokenizer-side preprocessing shared by all grammar engines.

The grammar engine never sees token *ids*; it matches the raw bytes each token
expands to. ``TokenizerInfo`` decodes the whole vocabulary to bytes once
(handling byte-level BPE such as GPT-2 / Llama-3) and records special tokens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional, Sequence

# Common tokenizers for engine microbenchmarks. The Llama-3 entry is an ungated
# mirror of meta-llama/Meta-Llama-3-8B-Instruct's tokenizer.
TOKENIZERS = {
    "gpt2": "gpt2",
    "llama3": "NousResearch/Meta-Llama-3-8B-Instruct",
}


@lru_cache(maxsize=None)
def _gpt2_byte_decoder() -> dict:
    """Inverse of GPT-2's bytes_to_unicode table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


@dataclass
class TokenizerInfo:
    decoded_vocab: List[bytes]                 # token id -> raw bytes ("" for special tokens)
    stop_token_ids: List[int]
    special_token_ids: List[int] = field(default_factory=list)
    name: str = ""

    @property
    def vocab_size(self) -> int:
        return len(self.decoded_vocab)

    @classmethod
    def from_huggingface(cls, tokenizer, vocab_size: Optional[int] = None,
                         stop_token_ids: Optional[Sequence[int]] = None) -> "TokenizerInfo":
        """Build from a HF tokenizer (object or name).

        ``vocab_size`` should be the *model's* vocab size (it may exceed the
        tokenizer's, e.g. padded embeddings); padding ids decode to ``b""`` and
        are treated as special.
        """
        if isinstance(tokenizer, str):
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(TOKENIZERS.get(tokenizer, tokenizer))
        vocab = tokenizer.get_vocab()                                   # str -> id
        size = max(vocab_size or 0, max(vocab.values()) + 1)
        byte_decoder = _gpt2_byte_decoder()
        special = set(tokenizer.all_special_ids)
        added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
        special |= {i for i, t in added.items() if getattr(t, "special", False)}

        decoded: List[bytes] = [b""] * size
        for tok, idx in vocab.items():
            if idx in special:
                continue
            if all(ch in byte_decoder for ch in tok):                   # byte-level BPE
                decoded[idx] = bytes(byte_decoder[ch] for ch in tok)
            else:                                                       # e.g. added tokens
                decoded[idx] = tok.encode("utf-8")
        special |= set(range(size)) - set(vocab.values())                 # padding ids

        if stop_token_ids is None:
            stop_token_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
        return cls(decoded, list(stop_token_ids), sorted(special),
                   name=getattr(tokenizer, "name_or_path", ""))
