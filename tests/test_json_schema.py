"""Stage 1 compiler + parser: language equivalence with XGrammar.

Feeds byte strings one byte at a time (GPT-2 has a token for every single
byte) to our NaiveMatcher and to XGrammar, and requires identical
accept/reject decisions at every byte and identical "can terminate" at the end.
No masks are computed, so many inputs can be checked quickly; bit-exact masks
are covered by test_engine_conformance.py.
"""
import json
import random

import pytest
from transformers import AutoTokenizer

from toolgrammar.grammar import TokenizerInfo, get_engine
from toolgrammar.grammar.json_schema import canonical, json_literal, schema_to_grammar
from toolgrammar.workloads import load_demo_tools, tool_call_schema
from toolgrammar.workloads.instances import dumps, random_instance

EDGE_SCHEMAS = {
    "primitives": {"type": "object", "properties": {
        "s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"},
        "b": {"type": "boolean"}, "z": {"type": "null"}}, "required": ["s", "i", "n"]},
    "all_optional": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}},
    "empty_props": {"type": "object", "properties": {}},
    "any_object": {"type": "object"},
    "any_value": {"type": "object", "properties": {"v": {}}, "required": ["v"]},
    "arrays": {"type": "object", "properties": {
        "xs": {"type": "array", "items": {"type": "integer"}},
        "objs": {"type": "array", "items": {"type": "object", "properties": {"k": {"enum": ["a", "b"]}},
                                            "required": ["k"]}},
        "nested": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "untyped": {"type": "array"}}, "required": ["xs"]},
    "enum_mixed": {"type": "object", "properties": {"e": {"enum": ["é", "北京", 1, 2.5, True, None, 'q"t']},
                                                    "c": {"const": "fixed"}}, "required": ["e", "c"]},
    "type_list_anyof": {"type": "object", "properties": {
        "t": {"type": ["string", "null"]},
        "u": {"anyOf": [{"type": "integer"}, {"type": "object", "properties": {"x": {"type": "boolean"}},
                                                "required": ["x"]}]}}, "required": ["t", "u"]},
    "tool_calls": tool_call_schema(load_demo_tools()),
}

TRICKY = [
    '{"s": "a", "i": 0, "n": 0}', '{"s": "a", "i": -0, "n": 0}', '{"s": "a", "i": 01, "n": 0}',
    '{"s": "a", "i": -12, "n": -0.5e+10}', '{"s": "a", "i": 1, "n": 1.}', '{"s": "a", "i": 1, "n": 1e}',
    '{"s": "a", "i": 1, "n": .5}', '{"s": "a", "i": 1, "n": 1E-07}', '{"s": "a", "i": 1, "n": -}',
    '{"s": "\\u00e9\\n\\t\\"\\\\\\/", "i": 1, "n": 2}', '{"s": "\\u12G4", "i": 1, "n": 2}',
    '{"s": "\\x", "i": 1, "n": 2}', '{"s": "tab\there", "i": 1, "n": 2}', '{"s": "é北京🙂", "i": 1, "n": 2}',
    '{"s":"a", "i": 1, "n": 2}', '{"s": "a",  "i": 1, "n": 2}', '{"i": 1, "s": "a", "n": 2}',
    '{"s": "a", "i": 1, "n": 2, "b": true, "z": null}', '{"s": "a", "i": 1, "n": 2, "z": null, "b": true}',
    '{}', '{"a": 1}', '{"b": "x"}', '{"a": 1, "b": "x"}', '{"b": "x", "a": 1}', '{, "b": "x"}',
    '{"v": {"k": [1, "x", null, {}], "y": []}}', '{"v": [ ]}', '{"v": tru}',
    '{"xs": []}', '{"xs": [1, 2], "objs": [{"k": "a"}, {"k": "b"}], "nested": [[1.5], []], "untyped": [{}]}',
    '{"xs": [1,2]}', '{"e": "é", "c": "fixed"}', '{"e": 2.5, "c": "fixed"}', '{"e": "q\\"t", "c": "fixed"}',
    '{"e": 3, "c": "fixed"}', '{"t": null, "u": 3}', '{"t": "x", "u": {"x": false}}', '{"t": 1, "u": 3}',
    # whitespace variants (valid only with any_whitespace)
    '{ "s" : "a" ,\n\t"i":1,"n" :2 }', '{\r\n}', '{ }', '{"xs": [ 1 ,2 ] }', '{"xs":[ ]}',
    '{"v": { "k" : [ 1 , {} , [ ] ] } }', '{"e" :"é","c":"fixed"}', '{ "a":1 , "b":"x" }', '{"a" 1}',
    '{"s": "a"  , "i": 1, "n": 2}', ' {"s": "a", "i": 1, "n": 2}', '{"s": "a", "i": 1, "n": 2} ',
]
BAD_BYTES = [b"\x80", b"\xc0\x80", b"\xc1\xbf", b"\xe0\x80\x80", b"\xe0\xa0\x80", b"\xed\xa0\x80",
             b"\xf0\x8f\xbf\xbf", b"\xf0\x90\x80\x80", b"\xf4\x90\x80\x80", b"\xf5\x80", b"\xff", b"\x00", b"\x1f"]


@pytest.fixture(scope="module", params=[False, True], ids=["compact", "any_ws"])
def engines(request):
    pytest.importorskip("xgrammar")
    tok = AutoTokenizer.from_pretrained("gpt2")
    info = TokenizerInfo.from_huggingface(tok)
    byte_tok = {info.decoded_vocab[i][0]: i for i in range(info.vocab_size) if len(info.decoded_vocab[i]) == 1}
    assert len(byte_tok) == 256
    ws = request.param
    return (get_engine("naive", info, any_whitespace=ws), get_engine("xgrammar", info, any_whitespace=ws),
            byte_tok, info.stop_token_ids[0])


def mutations(s: str, rng: random.Random, n: int):
    alphabet = list('{}[]":, -.0123456789eEtrufalsn\\') + ["é", "\t", "\n", "\r", "  "]
    for _ in range(n):
        i = rng.randrange(len(s) + 1)
        op = rng.randrange(3)
        if op == 0:
            yield s[:i] + rng.choice(alphabet) + s[i:]
        elif op == 1 and i < len(s):
            yield s[:i] + s[i + 1:]
        elif i < len(s):
            yield s[:i] + rng.choice(alphabet) + s[i + 1:]


def check_same_language(engines, schema, data: bytes):
    naive, xg, byte_tok, stop = engines
    m1 = naive.matcher(naive.compile_json_schema(schema))
    m2 = xg.matcher(xg.compile_json_schema(schema))
    for i, b in enumerate(data):
        a1, a2 = m1.accept_token(byte_tok[b]), m2.accept_token(byte_tok[b])
        assert a1 == a2, f"byte {i} ({data[:i + 1]!r}): ours={a1} xgrammar={a2}"
        if not a1:
            return
    assert m1.accept_token(stop) == m2.accept_token(stop), f"termination differs for {data!r}"


@pytest.mark.parametrize("name", list(EDGE_SCHEMAS))
def test_language_matches_xgrammar(engines, name):
    schema = EDGE_SCHEMAS[name]
    rng = random.Random(name)
    inputs = [dumps(random_instance(schema, rng)) for _ in range(15)]
    inputs += TRICKY
    inputs += [m for s in inputs[:15] for m in mutations(s, rng, 6)]
    for s in inputs:
        check_same_language(engines, schema, s.encode("utf-8"))
    prefix = b'{"s": "'
    for bad in BAD_BYTES:
        check_same_language(engines, EDGE_SCHEMAS["primitives"], prefix + bad + b'", "i": 1, "n": 1}')


def accepts(engines, schema, data: bytes) -> bool:
    naive, _, byte_tok, stop = engines
    m = naive.matcher(naive.compile_json_schema(schema))
    return all(m.accept_token(byte_tok[b]) for b in data) and m.accept_token(stop)


# XGrammar writes enum/const values compactly, doubles as %.17g, ints beyond int64 as doubles, DEL as \u007f
LITERALS = [0.1, 1.0, 1e-7, -0.0, 2.5, 2 ** 63, -2 ** 63, 12345678901234567890, True, None,
            "x\x7fy/", 'q"t', [1, 2], {"b": 1, "a": [None, "x"]}]


@pytest.mark.parametrize("value", LITERALS, ids=repr)
def test_enum_literals_match_xgrammar(engines, value):
    for schema in ({"enum": [value, "other"]}, {"const": value}):
        for text in {json_literal(value).decode(), json.dumps(value, ensure_ascii=False), dumps(value)}:
            check_same_language(engines, schema, text.encode("utf-8"))
        assert accepts(engines, schema, json_literal(value))


def test_objects_without_properties_match_xgrammar(engines):
    closed = [{"type": "object", "required": ["a"]}, {"type": "object", "additionalProperties": False},
              {"additionalProperties": False}, {"type": "object", "properties": {}, "additionalProperties": False}]
    for schema in closed + [{"type": "object"}, {"required": ["a"]}]:
        for text in ["{}", "{ }", '{"a": 1}', "[]", '"s"']:
            check_same_language(engines, schema, text.encode())
    assert all(accepts(engines, s, b"{}") and not accepts(engines, s, b'{"a": 1}') for s in closed)
    assert accepts(engines, {"type": "object"}, b'{"a": 1}') and accepts(engines, {"required": ["a"]}, b'"s"')


def test_unsupported_keywords_rejected():
    with pytest.raises(NotImplementedError):
        schema_to_grammar({"type": "integer", "minimum": 3})
    for ap in (True, {"type": "string"}):
        with pytest.raises(NotImplementedError):
            schema_to_grammar({"type": "object", "properties": {"a": {}}, "additionalProperties": ap})
    for empty in ({"enum": []}, {"anyOf": []}, {"type": []}):
        with pytest.raises(ValueError):
            schema_to_grammar(empty)


def test_canonical_distinguishes_closed_objects():
    # {"type": "object"} is any object, with additionalProperties: false only {}; content addresses must differ
    assert canonical({"type": "object"}) != canonical({"type": "object", "additionalProperties": False})


def test_grammar_prints():
    text = str(schema_to_grammar(EDGE_SCHEMAS["primitives"]))
    assert "*obj_" in text and "basic_string_sub" in text      # root is content-addressed
