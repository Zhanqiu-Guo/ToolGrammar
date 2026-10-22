"""Stage 1: JSON Schema subset -> grammar IR.

Generates the same *language* as XGrammar 0.2.8 ``compile_json_schema(...,
any_whitespace=False)`` (strict mode) for the supported subset; see
``docs/xgrammar_reference.md``. Masks are therefore bit-identical, which
``tests/test_engine_conformance.py`` checks.

Supported: ``type`` (object / array / string / integer / number / boolean /
null, or a list of them), ``properties`` + ``required`` (declaration order,
optional properties skippable, no additional properties), ``items``, ``enum``,
``const``, ``anyOf`` / ``oneOf``, untyped values (any JSON value), and an
``object`` without ``properties`` (any JSON object). Value constraints
(``minimum``, ``pattern``, ``maxLength``, ...) are rejected; the workload
normalizer strips them before both engines see the schema.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List

from .ir import CharClass, Grammar, Lit, Ref, char_class

SUPPORTED_TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")
_IGNORED_KEYS = {"type", "properties", "required", "items", "enum", "const", "anyOf", "oneOf",
                 "additionalProperties", "description", "title", "default", "$schema", "examples"}

COMMA = Lit(b", ")
COLON = Lit(b": ")


def json_literal(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": ")).encode("utf-8")


class SchemaCompiler:
    def __init__(self):
        self.g = Grammar()
        self._counter = 0

    def compile(self, schema: Dict[str, Any]) -> Grammar:
        root = self.g.declare("root")
        self.g.define("root", [(self.value(schema, "root_v"),)])
        self.g.root = root
        return self.g

    def _fresh(self, hint: str) -> str:
        self._counter += 1
        return f"{hint}_{self._counter}"

    # basic JSON building blocks (shared, defined once) -------------------------
    def basic_string(self) -> Ref:
        g = self.g
        if not g.has("basic_string"):
            hexd = char_class("A-Fa-f0-9")
            sub = g.declare("basic_string_sub")
            # Escapes are inlined (not a separate rule): same language, but an escape's
            # continuation stays inside basic_string_sub, whose FOLLOW is small, so the
            # Stage 2 cache leaves far fewer tokens context-dependent.
            g.define("basic_string_sub", [
                (Lit(b'"'),),
                (CharClass(((0, 0x1F), (ord('"'), ord('"')), (ord("\\"), ord("\\"))), negated=True), Ref(sub)),
                (Lit(b"\\"), char_class('"\\/bfnrt'), Ref(sub)),
                (Lit(b"\\u"), hexd, hexd, hexd, hexd, Ref(sub)),
            ])
            g.define("basic_string", [(Lit(b'"'), Ref(sub))])
        return g.ref("basic_string")

    def basic_integer(self) -> Ref:
        g = self.g
        if not g.has("basic_integer"):
            digits = g.star("basic_digits_star", char_class("0-9"))
            g.define("basic_integer", [(Lit(b"0"),), (char_class("1-9"), digits),
                                       (Lit(b"-"), char_class("1-9"), digits)])
        return g.ref("basic_integer")

    def basic_number(self) -> Ref:
        g = self.g
        if not g.has("basic_number"):
            d = char_class("0-9")
            digits = g.star("basic_digits_star", d)
            sign = g.optional("basic_number_sign", [Lit(b"-")])
            intpart = g.define("basic_number_int", [(Lit(b"0"),), (char_class("1-9"), digits)])
            frac = g.optional("basic_number_frac", [Lit(b"."), d, digits])
            exp_sign = g.optional("basic_number_exp_sign", [char_class("+-")])
            exp = g.optional("basic_number_exp", [char_class("eE"), exp_sign, d, digits])
            g.define("basic_number", [(sign, Ref(intpart), frac, exp)])
        return g.ref("basic_number")

    def basic_any(self) -> Ref:
        g = self.g
        if not g.has("basic_any"):
            any_ = g.declare("basic_any")
            s = self.basic_string()
            items = g.star("basic_array_items", Ref(g.define("basic_array_item", [(COMMA, Ref(any_))])))
            g.define("basic_array", [(Lit(b"["), Ref(any_), items, Lit(b"]")), (Lit(b"[]"),)])
            props = g.star("basic_object_props", Ref(g.define("basic_object_prop", [(COMMA, s, COLON, Ref(any_))])))
            g.define("basic_object", [(Lit(b"{"), s, COLON, Ref(any_), props, Lit(b"}")), (Lit(b"{}"),)])
            g.define("basic_any", [(self.basic_number(),), (s,), (Lit(b"true"),), (Lit(b"false"),),
                                   (Lit(b"null"),), (g.ref("basic_array"),), (g.ref("basic_object"),)])
        return g.ref("basic_any")

    # schema -> rule -------------------------------------------------------------
    def value(self, schema: Dict[str, Any], hint: str) -> Ref:
        if not isinstance(schema, dict):
            raise ValueError(f"unsupported schema: {schema!r}")
        unsupported = set(schema) - _IGNORED_KEYS
        if unsupported:
            raise NotImplementedError(f"unsupported JSON Schema keywords: {sorted(unsupported)}")
        g = self.g
        if "const" in schema:
            return Ref(g.define(self._fresh(hint + "_const"), [(Lit(json_literal(schema["const"])),)]))
        if "enum" in schema:
            return Ref(g.define(self._fresh(hint + "_enum"), [(Lit(json_literal(v)),) for v in schema["enum"]]))
        for key in ("anyOf", "oneOf"):
            if key in schema:
                alts = [(self.value(s, f"{hint}_case{i}"),) for i, s in enumerate(schema[key])]
                return Ref(g.define(self._fresh(hint + "_" + key), alts))
        t = schema.get("type")
        if isinstance(t, list):
            alts = [(self.value({**schema, "type": x}, f"{hint}_{x}"),) for x in t]
            return Ref(g.define(self._fresh(hint + "_types"), alts))
        if t is None:
            return self.object(schema, hint) if "properties" in schema else self.basic_any()
        if t not in SUPPORTED_TYPES:
            raise NotImplementedError(f"unsupported type {t!r}")
        if t == "string":
            return self.basic_string()
        if t == "integer":
            return self.basic_integer()
        if t == "number":
            return self.basic_number()
        if t == "boolean":
            return Ref(g.define("basic_boolean", [(Lit(b"true"),), (Lit(b"false"),)]))
        if t == "null":
            return Ref(g.define("basic_null", [(Lit(b"null"),)]))
        if t == "array":
            return self.array(schema, hint)
        return self.object(schema, hint)

    def array(self, schema: Dict[str, Any], hint: str) -> Ref:
        g = self.g
        if "items" not in schema:
            self.basic_any()
            return g.ref("basic_array")
        item = self.value(schema["items"], hint + "_item")
        name = self._fresh(hint + "_array")
        rest = g.star(name + "_rest", Ref(g.define(name + "_next", [(COMMA, item)])))
        return Ref(g.define(name, [(Lit(b"["), item, rest, Lit(b"]")), (Lit(b"[]"),)]))

    def object(self, schema: Dict[str, Any], hint: str) -> Ref:
        g = self.g
        if "properties" not in schema:
            self.basic_any()
            return g.ref("basic_object")
        props = list(schema["properties"].items())
        required = set(schema.get("required", []))
        name = self._fresh(hint + "_obj")
        if not props:
            return Ref(g.define(name, [(Lit(b"{}"),)]))
        # part_{i}_{e|n}: properties i.. remain; e = nothing emitted yet, n = something emitted
        parts = {(i, f): g.declare(f"{name}_part{i}{f}") for i in range(len(props) + 1) for f in "en"}
        g.define(f"{name}_part{len(props)}e", [()])
        g.define(f"{name}_part{len(props)}n", [()])
        for i, (key, sub) in enumerate(props):
            val = self.value(sub, f"{hint}_{_safe(key)}")
            kv = (Lit(json_literal(key)), COLON, val)
            emit_e = kv + (Ref(parts[i + 1, "n"]),)
            emit_n = (COMMA,) + kv + (Ref(parts[i + 1, "n"]),)
            skip = key not in required
            g.define(f"{name}_part{i}e", [emit_e] + ([(Ref(parts[i + 1, "e"]),)] if skip else []))
            g.define(f"{name}_part{i}n", [emit_n] + ([(Ref(parts[i + 1, "n"]),)] if skip else []))
        return Ref(g.define(name, [(Lit(b"{"), Ref(parts[0, "e"]), Lit(b"}"))]))


def _safe(key: str) -> str:
    return key if key.isidentifier() else "k" + hashlib.md5(key.encode()).hexdigest()[:6]


def schema_to_grammar(schema: Dict[str, Any]) -> Grammar:
    return SchemaCompiler().compile(schema)
