"""Stage 1 (+ Stage 3 sharing): JSON Schema subset -> grammar IR.

Generates the same *language* as XGrammar 0.2.8 ``compile_json_schema`` (strict
mode) for the supported subset, with ``any_whitespace=False`` (separators exactly
``", "`` / ``": "``) or ``any_whitespace=True`` (``[ \\n\\r\\t]*`` around every
structural character, as XGrammar uses inside structural tags); see
``docs/xgrammar_reference.md``. Masks are therefore bit-identical, which
``tests/test_engine_conformance.py`` checks.

Supported: ``type`` (object / array / string / integer / number / boolean /
null, or a list of them), ``properties`` + ``required`` (declaration order,
optional properties skippable, no additional properties), ``items``, ``enum``,
``const``, ``anyOf`` / ``oneOf``, untyped values (any JSON value), and an
``object`` without ``properties`` (any JSON object, or only ``{}`` if it has
``required`` or ``additionalProperties``, as in XGrammar). Value constraints
(``minimum``, ``pattern``, ``maxLength``, ...) and ``additionalProperties``
other than ``false`` are rejected; the workload normalizer strips the former
before both engines see the schema.

**Content addressing (Stage 3).** Every rule is named after a hash of the
canonical sub-schema it encodes, so compiling into a shared ``Grammar`` reuses
the existing rules for any fragment seen before (in another tool, schema, or
request). Identical fragments then have identical grammar positions, which is
what lets the mask cache be shared across schemas.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Optional

from .ir import CharClass, Grammar, Lit, Ref, Repeat, char_class

SUPPORTED_TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")
_IGNORED_KEYS = {"type", "properties", "required", "items", "enum", "const", "anyOf", "oneOf",
                 "additionalProperties", "description", "title", "default", "$schema", "examples"}
_SEMANTIC_KEYS = ("type", "properties", "required", "items", "enum", "const", "anyOf", "oneOf",
                  "additionalProperties")
WS = Repeat(char_class(" \n\r\t"))      # inlined [ \n\r\t]* (see ir.Repeat)


def json_literal(value: Any) -> bytes:
    """``value`` serialized as XGrammar writes enum/const values and property names:
    compact separators, DEL escaped, integers outside int64 and all floats as ``%.17g``."""
    return _literal(value).encode("utf-8")


def _literal(v: Any) -> str:
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False).replace("\x7f", "\\u007f")
    if v is None or isinstance(v, bool):
        return json.dumps(v)
    if isinstance(v, int) and -2 ** 63 <= v < 2 ** 63:
        return str(v)
    if isinstance(v, (int, float)) and math.isfinite(v):
        return format(float(v), ".17g")
    if isinstance(v, list):
        return "[" + ",".join(_literal(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(_literal(k) + ":" + _literal(x) for k, x in v.items()) + "}"
    raise ValueError(f"not a JSON value: {v!r}")


def canonical(schema: Any) -> str:
    """Canonical text of the parts of a schema that affect the language.

    Property order is kept (it changes the language); ``required`` is a set.
    """
    if isinstance(schema, dict):
        out = {}
        for k in _SEMANTIC_KEYS:
            if k not in schema:
                continue
            v = schema[k]
            if k == "properties":
                v = [[name, json.loads(canonical(sub))] for name, sub in v.items()]
            elif k == "required":
                v = sorted(v)
            elif k in ("items",):
                v = json.loads(canonical(v))
            elif k in ("anyOf", "oneOf"):
                v = [json.loads(canonical(x)) for x in v]
            out[k] = v
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(schema, ensure_ascii=False, separators=(",", ":"))


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


class SchemaCompiler:
    def __init__(self, grammar: Optional[Grammar] = None, any_whitespace: bool = False):
        self.g = grammar if grammar is not None else Grammar()
        self.ws_mode = any_whitespace
        self.sfx = "_ws" if any_whitespace else ""

    def compile_root(self, schema: Dict[str, Any]) -> int:
        """Compile ``schema`` into the (possibly shared) grammar; return its root rule id."""
        return self.value(schema).rule

    def compile(self, schema: Dict[str, Any]) -> Grammar:
        self.g.root = self.compile_root(schema)
        return self.g

    # separators ----------------------------------------------------------------
    def ws(self) -> tuple:
        if not self.ws_mode:
            return ()
        return (WS,)

    def comma(self) -> tuple:
        return self.ws() + (Lit(b","),) + self.ws() if self.ws_mode else (Lit(b", "),)

    def colon(self) -> tuple:
        return self.ws() + (Lit(b":"),) + self.ws() if self.ws_mode else (Lit(b": "),)

    def _open_close(self, o: bytes, c: bytes) -> tuple:
        """Alternative for an empty container: "{}" or "{" ws "}"."""
        return (Lit(o),) + self.ws() + (Lit(c),) if self.ws_mode else (Lit(o + c),)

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
        name = "basic_any" + self.sfx
        if not g.has(name):
            any_ = g.declare(name)
            s = self.basic_string()
            items = g.star("basic_array_items" + self.sfx,
                           Ref(g.define("basic_array_item" + self.sfx, [self.comma() + (Ref(any_),)])))
            g.define("basic_array" + self.sfx, [
                (Lit(b"["),) + self.ws() + (Ref(any_), items) + self.ws() + (Lit(b"]"),),
                self._open_close(b"[", b"]")])
            prop = g.define("basic_object_prop" + self.sfx, [self.comma() + (s,) + self.colon() + (Ref(any_),)])
            props = g.star("basic_object_props" + self.sfx, Ref(prop))
            g.define("basic_object" + self.sfx, [
                (Lit(b"{"),) + self.ws() + (s,) + self.colon() + (Ref(any_), props) + self.ws() + (Lit(b"}"),),
                self._open_close(b"{", b"}")])
            g.define(name, [(self.basic_number(),), (s,), (Lit(b"true"),), (Lit(b"false"),),
                            (Lit(b"null"),), (g.ref("basic_array" + self.sfx),), (g.ref("basic_object" + self.sfx),)])
        return g.ref(name)

    # schema -> rule -------------------------------------------------------------
    def value(self, schema: Dict[str, Any]) -> Ref:
        if not isinstance(schema, dict):
            raise ValueError(f"unsupported schema: {schema!r}")
        unsupported = set(schema) - _IGNORED_KEYS
        if unsupported:
            raise NotImplementedError(f"unsupported JSON Schema keywords: {sorted(unsupported)}")
        if schema.get("additionalProperties", False) is not False:
            raise NotImplementedError("only additionalProperties: false (or absent) is supported")
        for kw in ("enum", "anyOf", "oneOf", "type"):
            if schema.get(kw) == []:
                raise ValueError(f"empty {kw!r} list")
        g = self.g
        key = _digest(canonical(schema) + self.sfx)
        if "const" in schema:
            return Ref(g.define(f"const_{key}", [(Lit(json_literal(schema["const"])),)]))
        if "enum" in schema:
            return Ref(g.define(f"enum_{key}", [(Lit(json_literal(v)),) for v in schema["enum"]]))
        for kw in ("anyOf", "oneOf"):
            if kw in schema:
                name = f"anyof_{key}"
                if not g.has(name):
                    alts = [(self.value(s),) for s in schema[kw]]
                    g.define(name, alts)
                return g.ref(name)
        t = schema.get("type")
        if isinstance(t, list):
            name = f"types_{key}"
            if not g.has(name):
                g.define(name, [(self.value({**schema, "type": x}),) for x in t])
            return g.ref(name)
        if t is None:
            is_object = "properties" in schema or "additionalProperties" in schema
            return self.object(schema, key) if is_object else self.basic_any()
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
            return self.array(schema, key)
        return self.object(schema, key)

    def array(self, schema: Dict[str, Any], key: str) -> Ref:
        g = self.g
        if "items" not in schema:
            self.basic_any()
            return g.ref("basic_array" + self.sfx)
        name = f"array_{key}"
        if g.has(name):
            return g.ref(name)
        item = self.value(schema["items"])
        rest = g.star(name + "_rest", Ref(g.define(name + "_next", [self.comma() + (item,)])))
        return Ref(g.define(name, [(Lit(b"["),) + self.ws() + (item, rest) + self.ws() + (Lit(b"]"),),
                                   self._open_close(b"[", b"]")]))

    def object(self, schema: Dict[str, Any], key: str) -> Ref:
        g = self.g
        if not {"properties", "required", "additionalProperties"} & set(schema):
            self.basic_any()
            return g.ref("basic_object" + self.sfx)
        name = f"obj_{key}"
        if g.has(name):
            return g.ref(name)
        props = list(schema.get("properties", {}).items())
        required = set(schema.get("required", []))
        if not props:
            return Ref(g.define(name, [self._open_close(b"{", b"}")]))
        # part_{i}_{e|n}: properties i.. remain; e = nothing emitted yet, n = something emitted
        parts = {(i, f): g.declare(f"{name}_part{i}{f}") for i in range(len(props) + 1) for f in "en"}
        g.define(f"{name}_part{len(props)}e", [()])
        g.define(f"{name}_part{len(props)}n", [()])
        for i, (pkey, sub) in enumerate(props):
            val = self.value(sub)
            kv = (Lit(json_literal(pkey)),) + self.colon() + (val,)
            emit_e = kv + (Ref(parts[i + 1, "n"]),)
            emit_n = self.comma() + kv + (Ref(parts[i + 1, "n"]),)
            skip = pkey not in required
            g.define(f"{name}_part{i}e", [emit_e] + ([(Ref(parts[i + 1, "e"]),)] if skip else []))
            g.define(f"{name}_part{i}n", [emit_n] + ([(Ref(parts[i + 1, "n"]),)] if skip else []))
        return Ref(g.define(name, [(Lit(b"{"),) + self.ws() + (Ref(parts[0, "e"]),) + self.ws() + (Lit(b"}"),)]))


def schema_to_grammar(schema: Dict[str, Any], any_whitespace: bool = False) -> Grammar:
    return SchemaCompiler(any_whitespace=any_whitespace).compile(schema)
