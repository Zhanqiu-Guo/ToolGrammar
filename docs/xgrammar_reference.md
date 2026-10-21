# XGrammar reference grammars (Stage 1 target)

`tests/test_engine_conformance.py` requires our masks to be **bit-identical** to
official XGrammar 0.2.8 with `any_whitespace=False` (the configuration used by
`XGrammarEngine`). Below is the EBNF XGrammar generates, i.e. the exact
language Stage 1's `json_schema.py` must produce. Regenerate with:

```python
import json, xgrammar as xgr
print(xgr.Grammar.from_json_schema(json.dumps(schema), any_whitespace=False))
```

Details that are easy to get wrong:

* Separators are exactly `", "` and `": "`; no other whitespace anywhere.
* Properties appear in **declaration order**; an optional property may be
  skipped but never reordered (`root_part_k ::= "" | (", " "\"opt\"" ...)`).
* Strings: any char except control chars `\0-\x1f`, `"`, `\`; escapes `\" \\ \/ \b \f \n \r \t \uXXXX`.
* Integers: `0 | -?[1-9][0-9]*` (so `-0` and leading zeros are invalid).
  Numbers: `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`.
* `enum` / `const` values are serialized JSON literals (`"\"c\"" | "\"f\""`).
* `basic_string_sub` carries a **lookahead assertion** `(=([ \n\r\t]* [,}\]:]))`.
  It does not change the language (it only lets XGrammar classify more tokens as
  context-independent), so a naive matcher without lookahead can still be
  bit-exact. It matters for the Stage 2 cache.
* An untyped (`{}`, BFCL `any`) value becomes `basic_any` (any JSON value).

## Flat object with every primitive type

Schema: `{"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}, "x": {"type": "number"}, "u": {"enum": ["c", "f"]}, "opt": {"type": "boolean"}}, "required": ["city", "n", "x", "u"], "additionalProperties": false}`

```
basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" basic_any basic_array_items{0, -1} "]") | ("[" "]"))
basic_object ::= (("{" basic_string ": " basic_any basic_object_properties{0, -1} "}") | ("{" "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= ((", " basic_any))
basic_object_properties ::= ((", " basic_string ": " basic_any))
root ::= (("{" "\"city\"" ": " basic_string root_part_0 "}"))
root_prop_3 ::= (("\"c\"") | ("\"f\""))
root_part_3 ::= ("" | (", " "\"opt\"" ": " basic_boolean))
root_part_2 ::= ((", " "\"u\"" ": " root_prop_3 root_part_3))
root_part_1 ::= ((", " "\"x\"" ": " basic_number root_part_2))
root_part_0 ::= ((", " "\"n\"" ": " basic_integer root_part_1))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))

```

## Tool call over two demo tools (`tool_call_schema(load_demo_tools()[:2])`)

```
basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\r\t]* [,}\]:]))
basic_any ::= ((basic_number) | (basic_string) | (basic_boolean) | (basic_null) | (basic_array) | (basic_object))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_number ::= ((basic_number_1 basic_number_2 basic_number_3 basic_number_5))
basic_string ::= (("\"" basic_string_sub))
basic_boolean ::= (("true") | ("false"))
basic_null ::= (("null"))
basic_array ::= (("[" basic_any basic_array_items{0, -1} "]") | ("[" "]"))
basic_object ::= (("{" basic_string ": " basic_any basic_object_properties{0, -1} "}") | ("{" "}"))
basic_number_digits ::= (([0-9]))
basic_array_items ::= ((", " basic_any))
basic_object_properties ::= ((", " basic_string ": " basic_any))
root ::= ((root_case_0) | (root_case_1))
root_case_0 ::= (("{" "\"name\"" ": " root_case_0_prop_0 root_case_0_part_0 "}"))
root_case_0_prop_0 ::= (("\"get_weather\""))
root_case_0_prop_1 ::= (("{" "\"location\"" ": " root_case_0_prop_1_prop_0 root_case_0_prop_1_part_0 "}"))
root_case_0_prop_1_prop_0 ::= (("{" "\"city\"" ": " basic_string root_case_0_prop_1_prop_0_part_0 "}"))
root_case_0_prop_1_prop_0_part_0 ::= ("" | (", " "\"country\"" ": " basic_string))
root_case_0_prop_1_prop_1 ::= (("\"celsius\"") | ("\"fahrenheit\""))
root_case_0_prop_1_part_0 ::= ((", " "\"unit\"" ": " root_case_0_prop_1_prop_1))
root_case_0_part_0 ::= ((", " "\"arguments\"" ": " root_case_0_prop_1))
root_case_1 ::= (("{" "\"name\"" ": " root_case_1_prop_0 root_case_1_part_0 "}"))
root_case_1_prop_0 ::= (("\"web_search\""))
root_case_1_prop_1 ::= (("{" "\"query\"" ": " basic_string root_case_1_prop_1_part_0 "}"))
root_case_1_prop_1_prop_2 ::= (("\"en\"") | ("\"zh\"") | ("\"es\"") | ("\"fr\"") | ("\"de\"") | ("\"ja\""))
root_case_1_prop_1_part_1 ::= ("" | (", " "\"language\"" ": " root_case_1_prop_1_prop_2))
root_case_1_prop_1_part_0 ::= ((root_case_1_prop_1_part_1) | (", " "\"limit\"" ": " basic_integer root_case_1_prop_1_part_1))
root_case_1_part_0 ::= ((", " "\"arguments\"" ": " root_case_1_prop_1))
basic_integer_1 ::= ("" | ("-"))
basic_number_1 ::= ("" | ("-"))
basic_number_2 ::= (("0") | ([1-9] [0-9]*))
basic_number_3 ::= ("" | ("." basic_number_digits{1, -1}))
basic_number_4 ::= ("" | ([+\-]))
basic_number_5 ::= ("" | ([eE] basic_number_4 basic_number_digits{1, -1}))

```
