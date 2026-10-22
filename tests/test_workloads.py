import random

import jsonschema
import pytest

from toolgrammar.workloads import load_demo_tools, make_toolset, normalize_schema, tool_call_schema
from toolgrammar.workloads.instances import dumps, random_instance


def test_bfcl_normalization():
    s = normalize_schema({"type": "dict", "properties": {
        "x": {"type": "float", "description": "d", "optional": True, "default": 1.0},
        "t": {"type": "tuple", "items": {"type": "integer"}},
        "a": {"type": "any"},
        "type": {"type": "string"}}, "required": ["x"]})
    assert s["type"] == "object" and s["additionalProperties"] is False
    assert s["properties"]["x"] == {"type": "number"}
    assert s["properties"]["t"]["type"] == "array"
    assert s["properties"]["a"] == {}
    assert s["properties"]["type"] == {"type": "string"}
    jsonschema.Draft202012Validator.check_schema(s)


@pytest.mark.parametrize("complexity", ["simple", "nested", "enum"])
@pytest.mark.parametrize("n", [1, 4, 32])
def test_synthetic_instances_validate(complexity, n):
    tools = make_toolset(n, complexity, "medium", seed=1)
    assert make_toolset(n, complexity, "medium", seed=1) == tools
    schema = tool_call_schema(tools)
    jsonschema.Draft202012Validator.check_schema(schema)
    rng = random.Random(0)
    for _ in range(20):
        jsonschema.validate(random_instance(schema, rng), schema)


def test_overlap_knob():
    def shared(level):
        tools = make_toolset(32, overlap=level, seed=0)
        return sum(k in ("location", "date", "unit", "limit", "query", "language", "time_range", "verbose")
                   for t in tools for k in t["parameters"]["properties"])
    assert shared("low") < shared("medium") < shared("high")


def test_demo_tools():
    tools = load_demo_tools()
    schema = tool_call_schema(tools)
    obj = random_instance(schema, random.Random(0))
    assert dumps(obj).startswith('{"name": ')
    jsonschema.validate(obj, schema)


def test_bfcl_loader():
    from toolgrammar.workloads import bfcl_tools, load_bfcl

    try:
        ex = load_bfcl("multiple")
    except Exception as e:  # offline
        pytest.skip(f"BFCL download failed: {e}")
    assert len(ex) == 200 and ex[0]["function"]
    tools = list(bfcl_tools("multiple"))
    jsonschema.Draft202012Validator.check_schema(tool_call_schema(tools[:16]))


def test_undispatched_schema_is_looser():
    """The no-dispatch ablation accepts every valid call, and also mismatched name/arguments."""
    from toolgrammar.workloads import undispatched_tool_call_schema

    tools = load_demo_tools()
    strict, loose = tool_call_schema(tools), undispatched_tool_call_schema(tools)
    rng = random.Random(0)
    for _ in range(20):
        jsonschema.validate(random_instance(strict, rng), loose)
    wrong = {"name": "get_weather", "arguments": {"query": "x"}}       # web_search's arguments
    jsonschema.validate(wrong, loose)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(wrong, strict)
