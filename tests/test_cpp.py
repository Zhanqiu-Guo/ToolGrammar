"""C++ core vs the Python reference: identical masks, state handling, and sharing."""
import random

import numpy as np
import pytest
from transformers import AutoTokenizer

from toolgrammar.eval.replay import make_traces, replay
from toolgrammar.grammar import TokenizerInfo, get_engine
from toolgrammar.workloads import load_demo_tools, make_toolset, tool_call_schema
from toolgrammar.workloads.instances import random_tagged_text

pytest.importorskip("toolgrammar._core")


@pytest.fixture(scope="module")
def setup():
    tok = AutoTokenizer.from_pretrained("gpt2")
    return tok, TokenizerInfo.from_huggingface(tok)


@pytest.mark.parametrize("pair", [("cached", "cached_cpp"), ("toolgrammar", "toolgrammar_cpp")])
@pytest.mark.parametrize("fmt", ["json", "tags"])
def test_cpp_equals_python(setup, pair, fmt):
    tok, info = setup
    py_eng, cpp_eng = (get_engine(n, info) for n in pair)
    demo = load_demo_tools()
    rng = random.Random(3)
    for i, tools in enumerate([demo, make_toolset(6, "nested", "high", seed=7), demo[:2] + make_toolset(3, "enum", "low")]):
        if fmt == "tags":
            cp, cc = py_eng.compile_tool_tags(tools), cpp_eng.compile_tool_tags(tools)
            traces = [tok.encode(random_tagged_text(tools, rng)) + [50256] for _ in range(3)]
        else:
            cp, cc = py_eng.compile_tool_calls(tools), cpp_eng.compile_tool_calls(tools)
            traces = make_traces(tok, tool_call_schema(tools), 4, 50256, seed=i)
        for tr in traces:
            assert replay(cpp_eng, cc, tr, py_eng, cp).rejected_at is None


@pytest.mark.parametrize("ws", [False, True])
def test_cpp_any_whitespace(setup, ws):
    pytest.importorskip("xgrammar")
    tok, info = setup
    eng, xg = get_engine("cached_cpp", info, any_whitespace=ws), get_engine("xgrammar", info, any_whitespace=ws)
    schema = {"type": "object", "properties": {"a": {"type": "array", "items": {"type": "integer"}},
                                               "b": {"type": "string"}, "c": {}}, "required": ["a"]}
    c, rc = eng.compile_json_schema(schema), xg.compile_json_schema(schema)
    for text in ['{"a": [1, 2], "c": {"x": [true, null]}}', '{ "a" :[ ] ,"b":"é" }']:
        if not ws and " :" in text:
            continue
        tr = tok.encode(text) + [50256]
        assert replay(eng, c, tr, xg, rc).rejected_at is None


def test_cpp_matcher_state(setup):
    tok, info = setup
    eng = get_engine("toolgrammar_cpp", info)
    m = eng.matcher(eng.compile_tool_calls(load_demo_tools()))
    ids = tok.encode('{"name": "web_search", "arguments": {"query": "x"}}')
    before = m.allowed_tokens()
    for t in ids:
        assert m.accept_token(t)
    assert not m.accept_token(tok.encode("zzz")[0])           # invalid token leaves state unchanged
    assert m.accept_token(50256) and m.is_terminated()
    assert not m.allowed_tokens().any()
    m.rollback(len(ids) + 1)
    assert not m.is_terminated() and np.array_equal(m.allowed_tokens(), before)
    m.reset()
    assert np.array_equal(m.allowed_tokens(), before)


def test_cpp_store_shared_across_requests(setup):
    tok, info = setup
    eng = get_engine("toolgrammar_cpp_eager", info)
    eng.compile_tool_calls(load_demo_tools())
    n = eng.stats()["store_entries"]
    eng.compile_tool_calls(load_demo_tools()[::-1])           # new envelope, same tools
    assert eng.stats()["store_entries"] - n < 0.2 * n


def test_cpp_jit_warms_only_selected_tool(setup):
    tok, info = setup
    eng = get_engine("toolgrammar_cpp", info)
    tools = make_toolset(16, "nested", "low", seed=3)
    m = eng.matcher(eng.compile_tool_calls(tools))
    for t in tok.encode('{"name": "tool_5", "arguments": '):
        m.allowed_tokens()
        assert m.accept_token(t)
    m.allowed_tokens()
    assert eng.stats()["tools_warmed"] == 1
    assert eng.stats()["lazy_built"] == 1                       # and only its argument grammar was built


def test_cpp_vocab_released_with_tokenizer_info():
    import gc

    from toolgrammar.grammar import cpp

    small = TokenizerInfo([b"a", b"ab", b"b", b""], [3], [3])
    key = id(small)
    cpp.get_vocab(small)
    assert key in cpp._VOCABS
    del small
    gc.collect()
    assert key not in cpp._VOCABS
