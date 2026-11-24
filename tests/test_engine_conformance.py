"""Every engine must (1) accept random valid tool calls and (2) produce masks
bit-identical to official XGrammar on the supported schema subset.

Engines whose stage is not implemented yet are skipped; as Stages 1-3 land,
these tests turn on automatically. The naive engine checks all ~50K tokens in
Python every step (~0.3 s/mask), so it runs fewer traces and is marked slow.
"""
import pytest
from transformers import AutoTokenizer

from toolgrammar.eval.replay import make_traces, replay
from toolgrammar.grammar import ENGINES, EXTERNAL_ENGINES, TokenizerInfo, get_engine
from toolgrammar.grammar.tokenizer_info import TOKENIZERS
from toolgrammar.workloads import load_demo_tools, make_toolset, tool_call_schema

EDGE_TOOLS = [
    {"name": "edge_any", "parameters": {"type": "object", "properties": {"v": {}, "o": {"type": "object"}},
                                        "required": ["v"]}},
    {"name": "edge_arrays", "parameters": {"type": "object", "properties": {
        "xs": {"type": "array", "items": {"type": "number"}},
        "objs": {"type": "array", "items": {"type": "object", "properties": {"k": {"enum": ["é", "b", 3]}},
                                            "required": ["k"]}}}}},
    {"name": "edge_types", "parameters": {"type": "object", "properties": {
        "t": {"type": ["string", "null"]}, "i": {"type": "integer"}, "c": {"const": "x"}}, "required": ["t"]}},
]

TOOLSETS = {
    "demo": load_demo_tools,
    "simple4": lambda: make_toolset(4, "simple", "medium", seed=0),
    "nested4": lambda: make_toolset(4, "nested", "high", seed=1),
    "enum8": lambda: make_toolset(8, "enum", "low", seed=2),
    "edge": lambda: EDGE_TOOLS,
}
TRACES = {"naive": 3}          # default 10
SLOW = {"naive"}


@pytest.fixture(scope="module", params=["gpt2", "llama3"])
def tokenizer(request):
    tok = AutoTokenizer.from_pretrained(TOKENIZERS[request.param])
    return request.param, tok, TokenizerInfo.from_huggingface(tok)


@pytest.fixture(scope="module")
def reference(tokenizer):
    pytest.importorskip("xgrammar")
    return get_engine("xgrammar", tokenizer[2])


def _engine_params():
    for name in ENGINES:
        if name in EXTERNAL_ENGINES:      # own JSON language, not bit-comparable: tests/test_external_backends.py
            continue
        marks = [pytest.mark.slow] if name in SLOW else []
        yield pytest.param(name, marks=marks)


@pytest.mark.parametrize("toolset", list(TOOLSETS))
@pytest.mark.parametrize("engine_name", list(_engine_params()))
def test_engine_matches_xgrammar(engine_name, toolset, tokenizer, reference):
    tk_name, tok, info = tokenizer
    if tk_name == "llama3" and toolset not in ("demo", "edge"):
        pytest.skip("Llama-3: demo + edge tool sets only (keeps the suite fast)")
    tools = TOOLSETS[toolset]()
    try:
        engine = get_engine(engine_name, info)
    except ImportError as e:                      # C++ core not built
        pytest.skip(str(e))
    try:
        compiled = engine.compile_tool_calls(tools)
        engine.matcher(compiled)
    except NotImplementedError as e:
        pytest.skip(f"{engine_name}: {e}")
    ref_compiled = reference.compile_tool_calls(tools)
    n = TRACES.get(engine_name, 10)
    for trace in make_traces(tok, tool_call_schema(tools), n, info.stop_token_ids[0], seed=list(TOOLSETS).index(toolset)):
        stats = replay(engine, compiled, trace, reference, ref_compiled)
        assert stats.rejected_at is None, f"valid trace rejected at step {stats.rejected_at}: {tok.decode(trace)}"


def test_xgrammar_rejects_invalid(reference, tokenizer):
    _, tok, _ = tokenizer
    compiled = reference.compile_tool_calls(load_demo_tools())
    m = reference.matcher(compiled)
    for t in tok.encode('{"name": "', add_special_tokens=False):
        assert m.accept_token(t)
    assert not m.accept_token(tok.encode("delete", add_special_tokens=False)[0])   # not a tool-name prefix
