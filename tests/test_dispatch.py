"""Stage 3 ToolGrammar engine: sharing across schemas / requests and per-tool JIT
must not change masks (bit-identical to XGrammar), and must actually reuse work."""
import numpy as np
import pytest
from transformers import AutoTokenizer

from toolgrammar.eval.replay import make_traces, replay
from toolgrammar.grammar import TokenizerInfo, get_engine
from toolgrammar.grammar.dispatch import JSON_VALUE_FOLLOW
from toolgrammar.workloads import load_demo_tools, make_toolset, tool_call_schema


@pytest.fixture(scope="module")
def setup():
    pytest.importorskip("xgrammar")
    tok = AutoTokenizer.from_pretrained("gpt2")
    return tok, TokenizerInfo.from_huggingface(tok)


def _check(engine, ref, tok, info, tools, n=6, seed=0):
    c, rc = engine.compile_tool_calls(tools), ref.compile_tool_calls(tools)
    for tr in make_traces(tok, tool_call_schema(tools), n, info.stop_token_ids[0], seed=seed):
        assert replay(engine, c, tr, ref, rc).rejected_at is None
    return c


@pytest.mark.parametrize("ws", [False, True], ids=["compact", "any_ws"])
def test_shared_engine_sequence_matches_xgrammar(setup, ws):
    """One engine compiles overlapping tool sets in sequence (cross-request reuse)."""
    tok, info = setup
    tg = get_engine("toolgrammar", info, any_whitespace=ws)
    xg = get_engine("xgrammar", info, any_whitespace=ws)
    demo = load_demo_tools()
    sets = [demo, make_toolset(8, "nested", "high", seed=1), demo[:2] + make_toolset(4, "enum", "high", seed=2),
            demo[::-1]]
    for i, tools in enumerate(sets):
        _check(tg, xg, tok, info, tools, seed=i)
    assert tg.stats()["store_entries"] > 0


def test_reuse_across_requests(setup):
    tok, info = setup
    tg = get_engine("toolgrammar_eager", info)
    tools = load_demo_tools()
    first = tg.compile_tool_calls(tools)
    built = tg.store.built
    again = tg.compile_tool_calls(tools)                  # same tools, new request
    assert tg.store.built == built                          # nothing reclassified
    assert again.payload is first.payload and tg.grammar_cache_hits == 1   # whole-grammar cache hit
    reordered = tg.compile_tool_calls(tools[::-1])          # new envelope, same tools
    assert tg.store.built - built < 0.2 * built             # only the new anyOf root, if anything


def test_jit_warms_only_selected_tool(setup):
    tok, info = setup
    tg = get_engine("toolgrammar", info)
    tools = make_toolset(16, "nested", "low", seed=3)
    c = tg.compile_tool_calls(tools)
    cache = c.payload[1]
    m = tg.matcher(c)
    text = '{"name": "tool_5", "arguments": '
    for t in tok.encode(text):
        m.allowed_tokens()
        assert m.accept_token(t)
    m.allowed_tokens()
    assert cache.warmed == {5}


def test_widened_follow_is_superset(setup):
    _, info = setup
    tg = get_engine("toolgrammar", info)
    c = tg.compile_tool_calls(load_demo_tools())
    cache = c.payload[1]
    from toolgrammar.grammar.ir import first_follow
    exact = first_follow(tg.grammar, cache.parser.root)[1]
    for r in cache.rules:
        assert frozenset(exact[r]) <= cache.follow[r]
        if exact[r] <= JSON_VALUE_FOLLOW:
            assert cache.follow[r] == JSON_VALUE_FOLLOW


def test_jit_eager_lazy_same_masks(setup):
    tok, info = setup
    tools = load_demo_tools()
    engines = [get_engine("toolgrammar", info), get_engine("toolgrammar_eager", info),
               get_engine("toolgrammar", info, policy="lazy")]
    compiled = [e.compile_tool_calls(tools) for e in engines]
    matchers = [e.matcher(c) for e, c in zip(engines, compiled)]
    for t in tok.encode('{"name": "create_calendar_event", "arguments": {"title": "a", "time_range": '
                        '{"start": "1", "end": "2"}}}') + [50256]:
        masks = [m.allowed_tokens() for m in matchers]
        assert all(np.array_equal(masks[0], x) for x in masks[1:])
        assert all(m.accept_token(t) for m in matchers)


# --- structural tags / TagDispatch -------------------------------------------------

@pytest.mark.parametrize("tk", ["gpt2", "llama3"])
@pytest.mark.parametrize("engine_name", ["cached", "toolgrammar", "naive", "cached_cpp", "toolgrammar_cpp"])
def test_tags_match_xgrammar(engine_name, tk):
    """Free text + <function=NAME>{args}</function> tags, bit-identical to XGrammar's structural tags."""
    import random

    from toolgrammar.grammar.tokenizer_info import TOKENIZERS
    from toolgrammar.workloads.instances import random_tagged_text

    pytest.importorskip("xgrammar")
    if engine_name == "naive" and tk == "llama3":
        pytest.skip("naive on Llama-3 is too slow for the unit suite")
    if engine_name.endswith("_cpp"):
        pytest.importorskip("toolgrammar._core")
    tok = AutoTokenizer.from_pretrained(TOKENIZERS[tk])
    info = TokenizerInfo.from_huggingface(tok)
    tools = load_demo_tools()
    eng, xg = get_engine(engine_name, info), get_engine("xgrammar", info)
    c, rc = eng.compile_tool_tags(tools), xg.compile_tool_tags(tools)
    rng = random.Random(1)
    n = 2 if engine_name == "naive" else 8
    for _ in range(n):
        tr = tok.encode(random_tagged_text(tools, rng), add_special_tokens=False) + [info.stop_token_ids[0]]
        assert replay(eng, c, tr, xg, rc).rejected_at is None


def test_tags_shared_engine_sequence(setup):
    import random

    from toolgrammar.workloads.instances import random_tagged_text

    tok, info = setup
    tg, xg = get_engine("toolgrammar", info), get_engine("xgrammar", info)
    demo = load_demo_tools()
    rng = random.Random(2)
    for tools in [demo, demo[:2] + make_toolset(4, "nested", "high", seed=4), demo[::-1]]:
        c, rc = tg.compile_tool_tags(tools), xg.compile_tool_tags(tools)
        for _ in range(4):
            tr = tok.encode(random_tagged_text(tools, rng)) + [info.stop_token_ids[0]]
            assert replay(tg, c, tr, xg, rc).rejected_at is None


def test_tags_free_text_semantics(setup):
    tok, info = setup
    eng = get_engine("cached", info)
    c = eng.compile_tool_tags(load_demo_tools())

    def run(text: bytes, stop=True):
        m = eng.matcher(c)
        byte_tok = {info.decoded_vocab[i][0]: i for i in range(info.vocab_size) if len(info.decoded_vocab[i]) == 1}
        ok = all(m.accept_token(byte_tok[b]) for b in text)
        return ok and (m.accept_token(info.stop_token_ids[0]) if stop else True)

    assert run(b"") and run(b"hello <func") and run(b"\xff\x00 any bytes")
    assert not run(b"<function=", stop=True)                    # inside a tag: cannot stop
    assert not run(b"<function=unknown_tool>", stop=False)
    assert run(b'<<function=web_search>{"query": "x"}</function> bye')
