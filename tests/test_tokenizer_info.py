import pytest

from toolgrammar.grammar import TokenizerInfo
from toolgrammar.grammar.tokenizer_info import TOKENIZERS


@pytest.mark.parametrize("name", ["gpt2", "llama3"])
def test_decoded_vocab_matches_xgrammar(name):
    xgr = pytest.importorskip("xgrammar")
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(TOKENIZERS[name])
    ours = TokenizerInfo.from_huggingface(hf)
    ref = xgr.TokenizerInfo.from_huggingface(hf)
    special = set(ours.special_token_ids)
    assert ours.vocab_size == ref.vocab_size
    assert ours.stop_token_ids == list(ref.stop_token_ids)
    ref_vocab = ref.decoded_vocab
    for i, b in enumerate(ours.decoded_vocab):
        if i not in special:
            assert b == ref_vocab[i], i


def test_gpt2_bytes():
    ours = TokenizerInfo.from_huggingface("gpt2")
    assert ours.vocab_size == 50257
    assert ours.decoded_vocab[220] == b" "
    assert ours.decoded_vocab[50256] == b""        # <|endoftext|> is special
    assert ours.stop_token_ids == [50256]
