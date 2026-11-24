"""Other constrained-decoding engines (llguidance, outlines-core, lm-format-enforcer) as baselines.

They generate their own JSON language, so their masks are not compared with XGrammar's. What is
checked instead, on replayed valid tool calls: every trace token is allowed and accepted, special
tokens are never allowed, the stop token is allowed exactly when the call is complete, and an
invalid token is refused without disturbing the matcher. Each test skips when its package is missing.
"""
import os
import sys

import numpy as np
import pytest
from transformers import AutoTokenizer

from toolgrammar.eval.replay import make_traces, replay
from toolgrammar.grammar import ENGINES, EXTERNAL_ENGINES, TokenizerInfo, get_engine, parse_engine_spec
from toolgrammar.grammar.bitmask import allocate_bitmask, bitmask_to_bool
from toolgrammar.workloads import instances, load_demo_tools, make_toolset, tool_call_schema

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

PACKAGES = {"llguidance": "llguidance", "outlines": "outlines_core", "lmfe": "lmformatenforcer"}
TOOLSETS = {"demo": load_demo_tools, "nested4": lambda: make_toolset(4, "nested", "medium", seed=1)}
# engines that must accept every valid trace (lm-format-enforcer does not: see its tests below)
COMPLETE = ["llguidance", "llguidance@forcing=false", "llguidance@fresh=true", "outlines"]
ASCII_WORDS = ["Pittsburgh", "Tokyo", "meeting", "report", "hello world", "2026-11-04", "New York"]


@pytest.fixture(scope="module")
def setup():
    tok = AutoTokenizer.from_pretrained("gpt2")
    return tok, TokenizerInfo.from_huggingface(tok)


def _engine(spec, info):
    pytest.importorskip(PACKAGES[parse_engine_spec(spec)[0]])
    return get_engine(spec, info)


def _walk(engine, compiled, trace, info):
    """Replay ``trace`` by hand, checking the mask at every step. Returns the rejecting step or None."""
    special = np.zeros(info.vocab_size, dtype=bool)
    special[info.special_token_ids] = True
    stop = info.stop_token_ids[0]
    special[stop] = False
    m, bm = engine.matcher(compiled), allocate_bitmask(info.vocab_size)
    for step, tok in enumerate(trace):
        m.fill_next_token_bitmask(bm)
        allowed = bitmask_to_bool(bm, info.vocab_size)
        assert not (allowed & special).any(), f"special token allowed at step {step}"
        assert allowed[stop] == (tok == stop), f"stop token allowed={allowed[stop]} at step {step} of {len(trace)}"
        if not allowed[tok]:
            return step
        assert not m.is_terminated()
        assert m.accept_token(tok), f"allowed token refused at step {step}"
    assert m.is_terminated()
    assert not m.accept_token(stop)
    return None


def test_registry():
    assert EXTERNAL_ENGINES == set(PACKAGES) and EXTERNAL_ENGINES <= set(ENGINES)


@pytest.mark.parametrize("toolset", list(TOOLSETS))
@pytest.mark.parametrize("spec", COMPLETE)
def test_valid_traces_accepted(spec, toolset, setup):
    tok, info = setup
    engine = _engine(spec, info)
    tools = TOOLSETS[toolset]()
    compiled = engine.compile_tool_calls(tools)
    assert compiled.compile_s > 0
    traces = make_traces(tok, tool_call_schema(tools), 10, info.stop_token_ids[0], seed=3)
    for trace in traces:
        assert _walk(engine, compiled, trace, info) is None, tok.decode(trace)
    for trace in traces[:3]:                      # and through the benchmark's own harness
        assert replay(engine, compiled, trace).rejected_at is None


@pytest.mark.parametrize("spec", COMPLETE + ["lmfe"])
def test_invalid_tokens_refused(spec, setup):
    tok, info = setup
    engine = _engine(spec, info)
    tools = load_demo_tools()
    compiled = engine.compile_tool_calls(tools)
    m, bm = engine.matcher(compiled), allocate_bitmask(info.vocab_size)
    m.fill_next_token_bitmask(bm)
    allowed = bitmask_to_bool(bm, info.vocab_size)
    # the mask is in our packed layout: only tokens that can open the object are set
    # (lm-format-enforcer also allows leading whitespace)
    first = [info.decoded_vocab[i].lstrip() for i in np.flatnonzero(allowed)]
    assert b"{\"" in first and all(b.startswith(b"{") or (b == b"" and spec == "lmfe") for b in first)
    closers = [i for i, b in enumerate(info.decoded_vocab) if b.startswith(b"}")]
    assert closers and not allowed[closers].any()
    stop = info.stop_token_ids[0]
    assert not allowed[stop]
    for bad in (closers[0], tok.encode("hello")[0], stop):
        assert not m.accept_token(bad)
    assert not m.is_terminated()
    # refusing a token leaves the matcher usable: a valid call still goes through
    ascii_call = '{"name": "web_search", "arguments": {"query": "Tokyo"}}'
    for t in tok.encode(ascii_call) + [stop]:
        m.fill_next_token_bitmask(bm)
        assert bitmask_to_bool(bm, info.vocab_size)[t] and m.accept_token(t)
    assert m.is_terminated()
    m.reset()
    assert not m.is_terminated() and m.accept_token(tok.encode(ascii_call)[0])


def test_llguidance_vocabulary_matches_ours(setup):
    _, info = setup
    engine = _engine("llguidance", info)
    # llguidance reads the tokenizer itself; apart from its special-token marker byte the bytes are ours
    assert all(info.decoded_vocab[i] == b"\xff" for i in engine.vocab_mismatches())
    assert len(engine.vocab_mismatches()) <= 1


def test_llguidance_forcing_narrows_the_mask(setup):
    tok, info = setup
    forced, full = _engine("llguidance", info), _engine("llguidance@forcing=false", info)
    tools = load_demo_tools()
    cf, cu = forced.compile_tool_calls(tools), full.compile_tool_calls(tools)
    singletons = 0
    for trace in make_traces(tok, tool_call_schema(tools), 5, info.stop_token_ids[0], seed=5):
        mf, mu = forced.matcher(cf), full.matcher(cu)
        bf, bu = allocate_bitmask(info.vocab_size), allocate_bitmask(info.vocab_size)
        for t in trace:
            mf.fill_next_token_bitmask(bf)
            mu.fill_next_token_bitmask(bu)
            a, b = bitmask_to_bool(bf, info.vocab_size), bitmask_to_bool(bu, info.vocab_size)
            assert not (a & ~b).any()             # forcing only removes non-canonical tokenizations
            singletons += int(a.sum() == 1 and b.sum() > 1)
            assert mf.accept_token(t) and mu.accept_token(t)
    assert singletons > 0


def test_outlines_refuses_untyped_values(setup):
    """outlines-core 0.2.14 does not group the alternatives of an untyped value, so the regex of
    ``{"v": <any>}`` also matches a bare string or number. The adapter refuses such schemas instead
    of benchmarking another language."""
    _, info = setup
    engine = _engine("outlines", info)
    schema = {"type": "object", "properties": {"v": {}}, "required": ["v"], "additionalProperties": False}
    assert engine._build_regex('{"type": "object", "properties": {"v": {}}, "required": ["v"]}').count("|(null)|") == 1
    with pytest.raises(NotImplementedError):
        engine.compile_json_schema(schema)
    with pytest.raises(NotImplementedError):
        engine.compile_json_schema({"type": "array", "items": {"anyOf": [{"type": "string"}, {}]}})
    assert not engine._has_untyped(tool_call_schema(load_demo_tools()))


def test_lmfe_accepts_ascii_traces(setup, monkeypatch):
    tok, info = setup
    engine = _engine("lmfe", info)
    monkeypatch.setattr(instances, "WORDS", ASCII_WORDS)
    for toolset in TOOLSETS.values():
        tools = toolset()
        compiled = engine.compile_tool_calls(tools)
        for trace in make_traces(tok, tool_call_schema(tools), 5, info.stop_token_ids[0], seed=3):
            assert _walk(engine, compiled, trace, info) is None, tok.decode(trace)
    assert engine.stats()["lmfe_convert_us_mean"] > 0


def test_lmfe_rejects_multi_token_characters(setup):
    """Known limitation, reported by the benchmark as ``rejected_traces``: a character that GPT-2
    spells with several byte tokens is not in lm-format-enforcer's alphabet. Once it is complete the
    parser gives up: the rest of the valid call is masked and the stop token is offered mid-string."""
    tok, info = setup
    engine = _engine("lmfe", info)
    compiled = engine.compile_tool_calls(load_demo_tools())
    stop = info.stop_token_ids[0]
    trace = tok.encode('{"name": "web_search", "arguments": {"query": "北京"}}') + [stop]
    at = replay(engine, compiled, trace).rejected_at
    assert at is not None and at < len(trace) - 1
    m, bm = engine.matcher(compiled), allocate_bitmask(info.vocab_size)
    for t in trace[:at]:
        assert m.accept_token(t)
    m.fill_next_token_bitmask(bm)
    assert bitmask_to_bool(bm, info.vocab_size)[stop]


# ---- benchmark guard ----------------------------------------------------------------------------
def _cfg(engine):
    return {"engine": engine, "tokenizer": "gpt2", "tools": "demo", "format": "json", "traces": 2, "seed": 0,
            "check_against": None}


def test_bench_rows_for_external_engines(setup):
    import bench_mask

    tok, info = setup
    tools, traces = bench_mask.load_traces(tok, info, "demo", "json", 3, 0)
    for spec in ("llguidance", "outlines"):
        pytest.importorskip(PACKAGES[spec])
        row = bench_mask.run_cell(spec, info, tools, traces, "json")
        assert row["rejected_traces"] == 0 and row["compile_ms"] > 0 and row["steps"] == sum(map(len, traces))
        with pytest.raises(ValueError, match="check-against"):
            bench_mask.run_cell(spec, info, tools, traces, "json", ref=object())
    pytest.importorskip("lmformatenforcer")
    row = bench_mask.run_cell("lmfe", info, tools, traces, "json")
    assert 0 <= row["rejected_traces"] <= len(traces)       # counted, not raised


def test_bench_guard_statuses():
    """Each cell in its own process: a slow, oversized or failing engine becomes a row, not a crash."""
    pytest.importorskip("toolgrammar._core")
    import bench_mask

    ok = bench_mask.run_guarded(_cfg("cached_cpp"), timeout_s=120, memory_gb=8)
    assert ok["status"] == "ok" and ok["steps"] > 0 and ok["peak_rss_mb"] > 0
    late = bench_mask.run_guarded(_cfg("cached_cpp"), timeout_s=1e-4, memory_gb=8)
    assert late["status"] == "timeout" and "mask_us_p50" not in late
    big = bench_mask.run_guarded(_cfg("cached_cpp"), timeout_s=120, memory_gb=0.05)
    assert big["status"] == "oom"
    bad = bench_mask.run_guarded(_cfg("no_such_engine"), timeout_s=120, memory_gb=8)
    assert bad["status"] == "error" and "no_such_engine" in bad["error"]
