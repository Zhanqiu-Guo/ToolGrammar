import numpy as np
import pytest
from transformers import AutoTokenizer

from toolgrammar.decoding import generate, make_sampler
from toolgrammar.eval import validate_tool_call
from toolgrammar.grammar import TokenizerInfo, get_engine
from toolgrammar.workloads import load_demo_tools, tool_call_prompt


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("gpt2")


@pytest.fixture(scope="module")
def hf():
    from toolgrammar.model.hf_reference import HFGPT2

    return HFGPT2("gpt2", "cpu")


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_constrained_output_is_valid(tok, hf, temperature):
    pytest.importorskip("xgrammar")
    info = TokenizerInfo.from_huggingface(tok, vocab_size=50257)
    engine = get_engine("xgrammar", info)
    tools = load_demo_tools()
    compiled = engine.compile_tool_calls(tools)
    ids = tok.encode(tool_call_prompt(tools, "What's the weather in Pittsburgh in celsius?"))
    res = generate(hf, ids, 128, info.stop_token_ids, engine.matcher(compiled),
                   make_sampler(temperature, top_k=50, seed=0), tok)
    assert res.finish_reason == "stop", res.text
    assert validate_tool_call(res.text, tools) == (True, "")
    assert all(s.mask_fill_s > 0 for s in res.steps)


@pytest.mark.slow
def test_minitorch_greedy_matches_hf(tok, hf):
    from toolgrammar.model import load_gpt2

    ids = tok.encode("The capital of France is")
    ours = generate(load_gpt2("gpt2", "cpu"), ids, 8, [50256])
    ref = generate(hf, ids, 8, [50256])
    assert ours.output_ids == ref.output_ids
