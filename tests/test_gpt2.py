"""MiniTorch GPT-2 vs. Hugging Face GPT-2 (PyTorch)."""
import numpy as np
import pytest
from transformers import AutoTokenizer

PROMPT = 'Tools: get_weather. User: weather in Pittsburgh?\nCall: {"name": "get_weather", "arguments": {"'


@pytest.fixture(scope="module")
def ids():
    return np.array(AutoTokenizer.from_pretrained("gpt2").encode(PROMPT))


@pytest.fixture(scope="module")
def hf():
    from toolgrammar.model.hf_reference import HFGPT2

    return HFGPT2("gpt2", "cpu")


@pytest.fixture(scope="module")
def weights():
    from toolgrammar.model import load_hf_state_dict

    return load_hf_state_dict("gpt2")


def _model(weights, device, fused):
    from toolgrammar.model import GPT2, make_backend

    return GPT2(weights[0], weights[1], make_backend(device), use_fused_kernel=fused)


def _check(model, hf, ids, atol):
    ref = hf(ids, all_logits=True)[0]
    out = model(ids, all_logits=True)[0]
    assert np.abs(out - ref).max() < atol
    assert (out.argmax(-1) == ref.argmax(-1)).all()

    # KV-cache incremental decoding == full forward
    cache = model.new_cache()
    model(ids[:-4], cache)
    for t in ids[-4:]:
        last = model(np.array([t]), cache)[0]
    assert cache.seq_len == len(ids)
    np.testing.assert_allclose(last, out[-1], atol=atol)


def test_weights_shapes(weights):
    cfg, w = weights
    assert (cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.n_vocab) == (12, 12, 768, 50257)
    assert w["h.0.attn.c_attn.weight"].shape == (768, 2304)      # Conv1D: (in, out)
    assert w["h.0.mlp.c_proj.weight"].shape == (3072, 768)


@pytest.mark.slow
def test_parity_cpu(weights, hf, ids):
    _check(_model(weights, "cpu", False), hf, ids, atol=1e-3)


@pytest.mark.gpu
def test_parity_cuda(weights, hf, ids):
    _check(_model(weights, "cuda", False), hf, ids, atol=1e-2)


@pytest.mark.gpu
def test_parity_cuda_fused(weights, hf, ids):
    # fused layernorm uses eps=1e-8 instead of 1e-5 -> slightly looser tolerance
    _check(_model(weights, "cuda", True), hf, ids, atol=5e-2)
