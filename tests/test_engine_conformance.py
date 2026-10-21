"""Every engine must (1) accept random valid tool calls and (2) produce masks
bit-identical to official XGrammar on the supported schema subset.

Engines whose stage is not implemented yet are skipped; as Stages 1-3 land,
these tests turn on automatically.
"""
import pytest
from transformers import AutoTokenizer

from toolgrammar.eval.replay import make_traces, replay
from toolgrammar.grammar import ENGINES, TokenizerInfo, get_engine
from toolgrammar.workloads import load_demo_tools, make_toolset, tool_call_schema

TOOLSETS = {
    "demo": load_demo_tools,
    "simple4": lambda: make_toolset(4, "simple", "medium", seed=0),
    "nested4": lambda: make_toolset(4, "nested", "high", seed=1),
    "enum8": lambda: make_toolset(8, "enum", "low", seed=2),
}


@pytest.fixture(scope="module")
def gpt2():
    tok = AutoTokenizer.from_pretrained("gpt2")
    return tok, TokenizerInfo.from_huggingface(tok)


@pytest.fixture(scope="module")
def reference(gpt2):
    pytest.importorskip("xgrammar")
    return get_engine("xgrammar", gpt2[1])


@pytest.mark.parametrize("toolset", list(TOOLSETS))
@pytest.mark.parametrize("engine_name", list(ENGINES))
def test_engine_matches_xgrammar(engine_name, toolset, gpt2, reference):
    tok, info = gpt2
    tools = TOOLSETS[toolset]()
    engine = get_engine(engine_name, info)
    try:
        compiled = engine.compile_tool_calls(tools)
        engine.matcher(compiled)
    except NotImplementedError as e:
        pytest.skip(f"{engine_name}: {e}")
    ref_compiled = reference.compile_tool_calls(tools)
    for trace in make_traces(tok, tool_call_schema(tools), 10, info.stop_token_ids[0], seed=list(TOOLSETS).index(toolset)):
        stats = replay(engine, compiled, trace, reference, ref_compiled)
        assert stats.rejected_at is None, f"valid trace rejected at step {stats.rejected_at}: {tok.decode(trace)}"


def test_xgrammar_rejects_invalid(gpt2, reference):
    tok, info = gpt2
    compiled = reference.compile_tool_calls(load_demo_tools())
    m = reference.matcher(compiled)
    for t in tok.encode('{"name": "'):
        assert m.accept_token(t)
    assert not m.accept_token(tok.encode("delete")[0])     # not a tool-name prefix
