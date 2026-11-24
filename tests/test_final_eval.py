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


# ---- compile-time optimizations: same grammars, same sets ------------------------------------------------
def _reference_follow(g, root):
    """FOLLOW sets with plain Python sets (the implementation before the integer-set version)."""
    from toolgrammar.grammar.ir import Dispatch, Lit, Ref, Repeat, reachable

    n, rules = len(g.rules), reachable(g, root)
    nullable, first = [False] * n, [set() for _ in range(n)]

    def el_first(e):
        if isinstance(e, Lit):
            return {e.data[0]}, False
        if isinstance(e, Ref):
            return first[e.rule], nullable[e.rule]
        if isinstance(e, Dispatch):
            return set(range(256)), True
        if isinstance(e, Repeat):
            return {b for b in range(0x80) if e.cls.contains(b)}, True
        s = {b for b in range(0x80) if e.contains(b)}
        return (s | set(range(0xC2, 0xF5)) if e.allows_non_ascii else s), False

    def seq_first(seq):
        out = set()
        for e in seq:
            f, null = el_first(e)
            out |= f
            if not null:
                return out, False
        return out, True

    changed = True
    while changed:
        changed = False
        for r in rules:
            for alt in g.rules[r]:
                f, null = seq_first(alt)
                if not f <= first[r]:
                    first[r] |= f
                    changed = True
                if null and not nullable[r]:
                    nullable[r] = changed = True
    follow = [set() for _ in range(n)]
    changed = True
    while changed:
        changed = False
        for r in rules:
            for alt in g.rules[r]:
                for i, e in enumerate(alt):
                    targets = (e.rule,) if isinstance(e, Ref) else (e.targets if isinstance(e, Dispatch) else ())
                    if targets:
                        f, null = seq_first(alt[i + 1:])
                        add = f | (follow[r] if null else set())
                        for t in targets:
                            if not add <= follow[t]:
                                follow[t] |= add
                                changed = True
    return first, follow, nullable


@pytest.mark.parametrize("fmt", ["json", "json_ws", "tags"])
def test_integer_follow_sets_equal_reference(fmt):
    from toolgrammar.grammar.ir import Grammar, first_follow, first_follow_masks, mask_bytes
    from toolgrammar.grammar.json_schema import SchemaCompiler
    from toolgrammar.grammar.structural_tag import build_tag_grammar

    tools = load_demo_tools() + make_toolset(6, "nested", "medium", seed=2) + make_toolset(4, "enum", "low", seed=3)
    g = Grammar()
    if fmt == "tags":
        root = build_tag_grammar(g, tools)[0]
    else:
        root = SchemaCompiler(g, any_whitespace=fmt == "json_ws").compile_root(tool_call_schema(tools))
    rfirst, rfollow, rnull = _reference_follow(g, root)
    first, follow, null = first_follow(g, root)
    assert (first, follow, null) == (rfirst, rfollow, rnull)
    mfirst, mfollow, mnull = first_follow_masks(g, root)
    n = len(g.rules)
    assert [set(mask_bytes(mfollow.get(r, 0))) for r in range(n)] == rfollow
    assert [mnull.get(r, False) for r in range(n)] == rnull


def test_grammar_log_and_idempotent_define():
    from toolgrammar.grammar.ir import Grammar, Lit, Ref

    g = Grammar()
    a = g.define("a", [(Lit(b"x"),)])
    fwd = g.declare("b")
    assert g.log == [a]                                   # a declaration alone is not a body
    body = g.rules[a]
    g.define("a", [(Lit(b"x"),)])
    assert g.rules[a] is body and g.log == [a]            # same body: nothing changes, nothing logged
    g.define("b", [(Ref(a),)])
    star = g.star("s", Ref(a)).rule
    g.define("a", [(Lit(b"y"),)])
    assert g.log == [a, fwd, star, a]


def test_per_tool_cache_builds_the_same_grammar(setup):
    """compile_tool_calls assembles the root from cached per-tool results; it must be the rule the
    schema compiler creates for tool_call_schema(tools), and repeat tools must not be recompiled."""
    pytest.importorskip("xgrammar")
    pytest.importorskip("toolgrammar._core")
    tok, info = setup
    pool = make_toolset(12, "nested", "medium", seed=4) + load_demo_tools()
    for name in ("toolgrammar", "toolgrammar_cpp@lazy_tools=false"):
        eng, plain = get_engine(name, info), get_engine(name, info, tool_cache_size=0)
        xg = get_engine("xgrammar", info)
        for i, tools in enumerate([pool[:5], pool[3:9], pool[10:], [pool[0]], pool[:5][::-1]]):
            rules_before = len(eng.grammar.rules)
            c = eng.compile_tool_calls(tools)
            # the schema compiler finds every rule already there, root included
            n = len(eng.grammar.rules)
            root = eng._compiler().compile_root(tool_call_schema(tools))
            assert len(eng.grammar.rules) == n and n >= rules_before
            if name == "toolgrammar":
                assert c.payload[0].root == root
            cp, rc = plain.compile_tool_calls(tools), xg.compile_tool_calls(tools)
            for tr in make_traces(tok, tool_call_schema(tools), 3, info.stop_token_ids[0], seed=i):
                assert replay(eng, c, tr, xg, rc).rejected_at is None
                assert replay(plain, cp, tr, xg, rc).rejected_at is None
        assert eng.tool_entry_hits > 0 and plain.tool_entry_hits == 0
        assert len(eng.grammar.rules) == len(plain.grammar.rules)


def test_tool_cache_key_is_the_definition_text(setup):
    tok, info = setup
    eng = get_engine("toolgrammar", info, policy="lazy")
    tool = load_demo_tools()[0]
    eng.compile_tool_calls([tool])
    same = {"name": tool["name"], "description": "different words", "parameters": tool["parameters"]}
    eng.compile_tool_calls([same, load_demo_tools()[1]])
    assert eng.tool_entry_hits == 1                       # the description is not part of the grammar
    changed = {"name": tool["name"], "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}
    before = len(eng.grammar.rules)
    eng.compile_tool_calls([changed])
    assert eng.tool_entry_hits == 1 and len(eng.grammar.rules) > before   # same name, new schema: recompiled


def test_stream_benchmark_checks_masks(setup):
    pytest.importorskip("xgrammar")
    pytest.importorskip("toolgrammar._core")
    from bench_compile import run_stream

    tok, info = setup
    ref = get_engine("xgrammar@max_threads=1", info)
    row = run_stream("toolgrammar_cpp", tok, info, "gpt2", (6, "medium", "dynamic", "nested", 1, 12, "synthetic"), 5, ref)
    assert row["checked_steps"] > 50 and row["warm_engine_compile_ms"] > 0


def test_prewarm_moves_string_classification_to_construction(setup):
    pytest.importorskip("xgrammar")
    pytest.importorskip("toolgrammar._core")
    tok, info = setup
    xg = get_engine("xgrammar", info)
    tools = [load_demo_tools()[1]]                       # web_search: string, integer and enum arguments
    rc = xg.compile_tool_calls(tools)
    built = {}
    for prewarm in (True, False):
        eng = get_engine("toolgrammar_cpp", info, prewarm=prewarm)
        at_start = eng.stats()["store_built"]
        assert (at_start > 0) == prewarm and (eng.prewarm_ms > 0) == prewarm
        c = eng.compile_tool_calls(tools)
        for tr in make_traces(tok, tool_call_schema(tools), 4, info.stop_token_ids[0], seed=0):
            assert replay(eng, c, tr, xg, rc).rejected_at is None
        built[prewarm] = eng.stats()["store_built"] - at_start
    assert built[True] < built[False]                    # the string entries were already there


# ---- lazy per-tool argument grammars ----------------------------------------------------------------------
def _call_tokens(tok, tool, seed=0):
    import random

    from toolgrammar.workloads.instances import dumps, random_instance
    from toolgrammar.workloads.tool_call import normalize_tool

    t = normalize_tool(tool)
    call = {"name": t["name"], "arguments": random_instance(t["parameters"], random.Random(seed))}
    return tok.encode(dumps(call), add_special_tokens=False) + [50256]


@pytest.mark.parametrize("ws", [False, True], ids=["compact", "any_ws"])
def test_lazy_tools_build_only_what_is_called(setup, ws):
    """The argument grammar of a tool is built when a call first enters it; masks stay those of
    XGrammar for the whole tool set, whatever was or was not built."""
    pytest.importorskip("xgrammar")
    pytest.importorskip("toolgrammar._core")
    tok, info = setup
    tools = load_demo_tools() + make_toolset(8, "nested", "medium", seed=6)
    eng = get_engine("toolgrammar_cpp", info, any_whitespace=ws)
    xg = get_engine("xgrammar", info, any_whitespace=ws)
    c, rc = eng.compile_tool_calls(tools), xg.compile_tool_calls(tools)
    assert eng.stats()["lazy_built"] == 0                          # compiling builds no argument grammar
    rules_after_compile = eng.stats()["grammar_rules"]
    called = [tools[1], tools[7], tools[1]]
    for i, tool in enumerate(called):
        assert replay(eng, c, _call_tokens(tok, tool, i), xg, rc).rejected_at is None
    assert eng.stats()["lazy_built"] == 2 and eng.stats()["grammar_rules"] > rules_after_compile
    # a tool built through one grammar is ready in another grammar that contains it
    other = [tools[7], tools[2], tools[1]]
    c2, rc2 = eng.compile_tool_calls(other), xg.compile_tool_calls(other)
    for i, tool in enumerate(other):
        assert replay(eng, c2, _call_tokens(tok, tool, 10 + i), xg, rc2).rejected_at is None
    assert eng.stats()["lazy_built"] == 3
    # and the first grammar still works after tools were built behind its back
    assert replay(eng, c, _call_tokens(tok, tools[2], 20), xg, rc).rejected_at is None
    assert eng.stats()["lazy_built"] == 3


def test_lazy_tools_accept_without_masks_and_rollback(setup):
    """Callers that only accept tokens (no mask) and matcher rollback / reset also trigger the build."""
    pytest.importorskip("toolgrammar._core")
    tok, info = setup
    tools = load_demo_tools()
    eng = get_engine("toolgrammar_cpp", info)
    ref = get_engine("toolgrammar_cpp", info, lazy_tools=False)
    m, r = eng.matcher(eng.compile_tool_calls(tools)), ref.matcher(ref.compile_tool_calls(tools))
    ids = _call_tokens(tok, tools[3], 1)
    for t in ids[:-1]:
        assert m.accept_token(t) and r.accept_token(t)
    assert eng.stats()["lazy_built"] == 1
    m.rollback(5), r.rollback(5)
    assert np.array_equal(m.allowed_tokens(), r.allowed_tokens())
    m.reset(), r.reset()
    for t in _call_tokens(tok, tools[0], 2):
        assert np.array_equal(m.allowed_tokens(), r.allowed_tokens())
        assert m.accept_token(t) and r.accept_token(t)
    assert m.is_terminated() and eng.stats()["lazy_built"] == 2


def test_lazy_rule_error_without_handler():
    """The C++ parser refuses to enter a lazy rule instead of treating it as a rule that matches nothing."""
    core = pytest.importorskip("toolgrammar._core")
    vocab = core.Vocab([b"a", b"b", b"ab", b""], [3], [3])
    store = core.Store(vocab)
    store.set_rule(0, [[("L", b"a"), ("R", 1)]])
    store.set_lazy(1)
    view = core.View(store, 0, {}, {}, [], False)
    m = core.Matcher(view)
    with pytest.raises(core.LazyRule, match="^1$"):
        m.accept(0)                                               # "a" then the lazy rule
    store.set_rule(1, [[("L", b"b")]])
    assert m.accept(0) and m.accept(1)


@pytest.mark.parametrize("ws", [False, True], ids=["compact", "any_ws"])
def test_lazy_follow_sets_are_those_of_the_whole_grammar(setup, ws):
    """The lazy engine never runs a FOLLOW fixpoint over a request's grammar: it reads the
    envelope's FOLLOW sets off its shape and adds each built tool's sets, computed once per tool.
    The result must equal the fixpoint over the whole grammar, whatever the build order."""
    pytest.importorskip("toolgrammar._core")
    from toolgrammar.grammar.ir import first_follow_masks, reachable

    tok, info = setup
    tools = load_demo_tools() + make_toolset(10, "nested", "high", seed=9)
    eng = get_engine("toolgrammar_cpp", info, any_whitespace=ws)
    c = eng.compile_tool_calls(tools)
    lg = c.payload

    def check():
        rules = reachable(eng.grammar, lg.root)
        want = first_follow_masks(eng.grammar, lg.root, rules)[1]
        assert {r: lg.masks[r] for r in rules} == want

    check()                                                   # nothing built yet
    for i in (3, 9, 0, 12):
        m = eng.matcher(c)
        for t in _call_tokens(tok, tools[i], i)[:-1]:
            assert m.accept_token(t)
        check()
    assert eng.stats()["lazy_built"] == 4
    c2 = eng.compile_tool_calls(tools[::-1][:6] + [tools[3]])   # a new grammar over built and unbuilt tools
    lg = c2.payload
    check()


def test_normalized_tools_are_shared_and_give_the_same_schema():
    """The benchmarks normalize tools once, before timing. That must not change the schema any
    engine compiles, and normalizing again must not copy."""
    import json

    from toolgrammar.workloads.tool_call import NormalizedTool, normalize_tool, normalize_tools

    raw = [{"name": "f", "description": "d", "parameters": {"type": "dict", "properties": {
        "x": {"type": "float", "description": "a number", "minimum": 0},
        "tags": {"type": "list", "items": {"type": "str"}}}, "required": ["x"]}},
        {"name": "g"}]
    before = json.dumps(raw, sort_keys=True)
    norm = normalize_tools(raw)
    assert json.dumps(raw, sort_keys=True) == before                  # the input is not modified
    assert all(isinstance(t, NormalizedTool) for t in norm)
    assert normalize_tool(norm[0]) is norm[0] and normalize_tools(norm) == norm
    assert norm[0]["parameters"]["properties"]["x"] == {"type": "number"}
    assert tool_call_schema(norm) == tool_call_schema(raw)

