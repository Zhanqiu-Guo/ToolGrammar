"""Pieces added for the final evaluation: engine option specs, fair-baseline switches, ablation
switches, mask application in C++, overlap of mask fill and forward pass, tagged-output
validation, request-stream modes and memory accounting."""
import os
import sys

import numpy as np
import pytest
from transformers import AutoTokenizer

from toolgrammar.decoding import generate, make_sampler
from toolgrammar.eval import validate_tagged_text
from toolgrammar.eval.replay import make_traces, replay
from toolgrammar.grammar import TokenizerInfo, get_engine, parse_engine_spec
from toolgrammar.grammar.bitmask import (allocate_bitmask, apply_bitmask_inplace, apply_bitmask_numpy,
                                         bitmask_from_bool, masked_argmax)
from toolgrammar.workloads import load_demo_tools, make_toolset, tool_call_prompt, tool_call_schema

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))


@pytest.fixture(scope="module")
def setup():
    tok = AutoTokenizer.from_pretrained("gpt2")
    return tok, TokenizerInfo.from_huggingface(tok)


# ---- engine specs -----------------------------------------------------------------------------
def test_parse_engine_spec():
    assert parse_engine_spec("xgrammar") == ("xgrammar", {})
    assert parse_engine_spec("xgrammar@max_threads=1") == ("xgrammar", {"max_threads": 1})
    assert parse_engine_spec("toolgrammar_cpp@widen_follow=false,grammar_cache_size=0") == (
        "toolgrammar_cpp", {"widen_follow": False, "grammar_cache_size": 0})
    assert parse_engine_spec("toolgrammar@policy=eager") == ("toolgrammar", {"policy": "eager"})
    with pytest.raises(ValueError):
        parse_engine_spec("xgrammar@max_threads")


def test_xgrammar_thread_option_keeps_masks(setup):
    pytest.importorskip("xgrammar")
    tok, info = setup
    one, default = get_engine("xgrammar@max_threads=1", info), get_engine("xgrammar", info)
    assert one.max_threads == 1 and default.max_threads is None
    tools = make_toolset(6, "nested", "medium", seed=5)
    c1, cd = one.compile_tool_calls(tools), default.compile_tool_calls(tools)
    for tr in make_traces(tok, tool_call_schema(tools), 3, info.stop_token_ids[0], seed=1):
        assert replay(one, c1, tr, default, cd).rejected_at is None


# ---- ablation switches: masks unchanged, sharing reduced ----------------------------------------
@pytest.mark.parametrize("name", ["toolgrammar", "toolgrammar_cpp"])
def test_follow_widening_switch(setup, name):
    pytest.importorskip("xgrammar")
    if name.endswith("_cpp"):
        pytest.importorskip("toolgrammar._core")
    tok, info = setup
    xg = get_engine("xgrammar", info)
    wide, exact = get_engine(name, info, policy="eager"), get_engine(name, info, policy="eager", widen_follow=False)
    for i, tools in enumerate([load_demo_tools(), make_toolset(8, "nested", "high", seed=1)]):
        rc = xg.compile_tool_calls(tools)
        for eng in (wide, exact):
            c = eng.compile_tool_calls(tools)
            for tr in make_traces(tok, tool_call_schema(tools), 4, info.stop_token_ids[0], seed=i):
                assert replay(eng, c, tr, xg, rc).rejected_at is None
    # exact FOLLOW sets split entries that the widened key shares
    assert exact.stats()["store_entries"] > wide.stats()["store_entries"]


def test_grammar_cache_can_be_disabled(setup):
    pytest.importorskip("toolgrammar._core")
    tok, info = setup
    eng = get_engine("toolgrammar_cpp@grammar_cache_size=0", info)
    tools = load_demo_tools()
    a, b = eng.compile_tool_calls(tools), eng.compile_tool_calls(tools)
    assert eng.grammar_cache_hits == 0 and a.payload is not b.payload
    st = eng.stats()
    assert st["store_lookups"] > st["store_built"]          # the second compile reused the store


# ---- mask application -----------------------------------------------------------------------------
@pytest.mark.parametrize("V", [1, 31, 32, 33, 1000, 50257])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cpp_apply_and_argmax_match_numpy(V, dtype):
    pytest.importorskip("toolgrammar._core")
    rng = np.random.default_rng(V)
    for density in (0.0, 0.002, 0.5, 1.0):
        allowed = rng.random(V) < density
        bm = bitmask_from_bool(allowed)
        bm[-1] |= np.int32(-1) << np.int32(V % 32) if V % 32 else np.int32(0)      # padding bits set
        logits = rng.standard_normal(V).astype(dtype)
        logits[rng.integers(0, V, size=3)] = logits.max() + 1                       # ties for the maximum
        ref = apply_bitmask_numpy(logits.copy(), bm)
        got = apply_bitmask_inplace(logits.copy(), bm, backend="cpp")
        assert np.array_equal(ref, got)
        want = int(np.argmax(ref)) if allowed.any() else -1
        assert masked_argmax(logits, bm, backend="cpp") == want
        assert masked_argmax(logits, bm, backend="numpy") == want


def test_apply_falls_back_for_batched_logits():
    bm = allocate_bitmask(40, batch=2, fill_all=False)
    bm[:, 0] = 1
    logits = np.zeros((2, 40), dtype=np.float32)
    apply_bitmask_inplace(logits, bm)
    assert np.isfinite(logits).sum() == 2 and np.isfinite(logits[:, 0]).all()


# ---- decode loop ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def hf():
    from toolgrammar.model.hf_reference import HFGPT2

    return HFGPT2("gpt2", "cpu")


@pytest.mark.parametrize("engine", ["toolgrammar_cpp", "xgrammar", "toolgrammar"])
def test_overlap_and_apply_variants_give_same_tokens(setup, hf, engine):
    pytest.importorskip("xgrammar")
    pytest.importorskip("toolgrammar._core")
    tok, _ = setup
    info = TokenizerInfo.from_huggingface(tok, vocab_size=50257)
    tools = load_demo_tools()
    ids = tok.encode(tool_call_prompt(tools, "Email Alice that the report is ready."))
    outs = []
    for apply, overlap in [("numpy", False), ("cpp", False), ("argmax", False), ("numpy", True), ("argmax", True)]:
        eng = get_engine(engine, info)
        res = generate(hf, ids, 48, info.stop_token_ids, eng.matcher(eng.compile_tool_calls(tools)),
                       tokenizer=tok, apply=apply, overlap=overlap)
        outs.append(res.output_ids)
        assert all(s.overlapped == (overlap and i > 0) for i, s in enumerate(res.steps))
        assert res.decode_tokens_per_s > 0 and len(res.decode_steps) == len(res.steps) - 1
    assert all(o == outs[0] for o in outs)


def test_argmax_apply_is_ignored_when_sampling(setup, hf):
    pytest.importorskip("toolgrammar._core")
    tok, _ = setup
    info = TokenizerInfo.from_huggingface(tok, vocab_size=50257)
    tools = load_demo_tools()
    ids = tok.encode(tool_call_prompt(tools, "What's the weather in Pittsburgh in celsius?"))
    runs = []
    for apply in ("numpy", "argmax"):
        eng = get_engine("toolgrammar_cpp", info)
        runs.append(generate(hf, ids, 32, info.stop_token_ids, eng.matcher(eng.compile_tool_calls(tools)),
                             make_sampler(1.0, top_k=50, seed=0), tok, apply=apply).output_ids)
    assert runs[0] == runs[1]


# ---- tagged output ------------------------------------------------------------------------------------
def test_validate_tagged_text():
    tools = load_demo_tools()
    ok = 'Sure. <function=web_search>{"query": "a </function> b"}</function> done'
    assert validate_tagged_text(ok, tools) == (True, "", 1)
    assert validate_tagged_text("no call here, a < b", tools) == (True, "", 0)
    two = ok + ' <function=get_weather>{ "location": {"city": "Paris"}, "unit": "celsius" }</function>'
    assert validate_tagged_text(two, tools)[2] == 2
    assert not validate_tagged_text('<function=nope>{}</function>', tools)[0]
    assert not validate_tagged_text('<function=web_search>{"query": 1}</function>', tools)[0]
    assert not validate_tagged_text('<function=web_search>{"query": "x"}', tools)[0]
    assert not validate_tagged_text('text <function=web_sea', tools)[0]


def test_tag_prompt_format():
    tools = load_demo_tools()
    assert tool_call_prompt(tools, "q").endswith("User: q\nCall:")
    p = tool_call_prompt(tools, "q", format="tags")
    assert p.endswith("User: q\nAssistant:") and "<function=get_time>" in p


# ---- request streams ----------------------------------------------------------------------------------
def test_request_stream_modes():
    from bench_compile import request_stream

    names = lambda reqs: [[t["name"] for t in r] for r in reqs]
    static = names(request_stream(4, "medium", "static", 5, 64, "nested", 0))
    assert all(r == static[0] for r in static)
    dynamic = names(request_stream(4, "medium", "dynamic", 5, 64, "nested", 0))
    assert len({n for r in dynamic for n in r}) > 4 and all(len(set(r)) == 4 for r in dynamic)
    disjoint = names(request_stream(4, "medium", "disjoint", 5, 64, "nested", 0))
    flat = [n for r in disjoint for n in r]
    assert len(flat) == len(set(flat)) == 20                      # no tool is ever seen twice
    assert names(request_stream(4, "medium", "disjoint", 5, 64, "nested", 0)) == disjoint   # deterministic


def test_disjoint_stream_reuses_less_than_recurring(setup):
    pytest.importorskip("toolgrammar._core")
    from bench_compile import run_stream

    tok, info = setup
    rows = {mode: run_stream("toolgrammar_cpp", tok, info, "gpt2", (8, "medium", mode, "nested", 0, 16, "synthetic"), 6)
            for mode in ("dynamic", "disjoint")}
    assert 0 <= rows["disjoint"]["warm_store_hit_rate"] < rows["dynamic"]["warm_store_hit_rate"] <= 1
    assert len(rows["dynamic"]["req_first_mask_ms"]) == 6


# ---- memory accounting -----------------------------------------------------------------------------------
def test_memory_accounting_covers_more_than_token_lists(setup):
    pytest.importorskip("toolgrammar._core")
    tok, info = setup
    eng = get_engine("toolgrammar_cpp_eager", info)
    eng.compile_tool_calls(make_toolset(4, "nested", "medium", seed=0))
    a = eng.stats()
    assert a["memory_bytes"] > a["store_bytes"] > 0 and a["vocab_bytes"] > 0
    eng.compile_tool_calls(make_toolset(8, "nested", "medium", seed=1))
    assert eng.stats()["memory_bytes"] > a["memory_bytes"]
    stage2 = get_engine("cached_cpp", info)
    stage2.compile_tool_calls(make_toolset(4, "nested", "medium", seed=0))
    assert stage2.stats()["memory_bytes"] > stage2.stats()["store_bytes"]


# ---- compact arguments inside structural tags ----------------------------------------------------------
def test_compact_tag_grammar(setup):
    """``tag_any_whitespace=False``: same masks from the Python and C++ engines, compact calls are
    accepted, and whitespace between JSON tokens of a call is not."""
    pytest.importorskip("toolgrammar._core")
    import random

    from toolgrammar.workloads.instances import random_tagged_text

    tok, info = setup
    tools = load_demo_tools()
    py_eng = get_engine("toolgrammar", info, tag_any_whitespace=False)
    cpp_eng = get_engine("toolgrammar_cpp", info, tag_any_whitespace=False)
    cp, cc = py_eng.compile_tool_tags(tools), cpp_eng.compile_tool_tags(tools)
    rng = random.Random(0)
    for _ in range(6):
        trace = tok.encode(random_tagged_text(tools, rng)) + [info.stop_token_ids[0]]
        assert replay(cpp_eng, cc, trace, py_eng, cp).rejected_at is None

    def accepts(engine, compiled, text):
        m = engine.matcher(compiled)
        return all(m.accept_token(t) for t in tok.encode(text))

    spaced = '<function=web_search>{"query": "x" }</function>'
    assert accepts(cpp_eng, cc, '<function=web_search>{"query": "x"}</function>')
    assert not accepts(cpp_eng, cc, spaced)
    default = get_engine("toolgrammar_cpp", info)
    assert accepts(default, default.compile_tool_tags(tools), spaced)
