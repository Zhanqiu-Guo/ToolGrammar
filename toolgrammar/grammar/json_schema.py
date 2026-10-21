"""Stage 1: JSON Schema subset -> grammar IR.

Supported subset (proposal section 3): ``string`` (with escaping), ``integer``,
``number``, ``boolean``, ``null``, ``enum`` / ``const``, ``object`` with
``properties`` / ``required`` (properties emitted in declaration order,
no additional properties), ``array`` with ``items``, nested objects, ``anyOf``.

Output formatting should match the XGrammar baseline configuration
(``any_whitespace=False``: ``{"a": 1, "b": 2}``, separators ``", "`` and ``": "``),
so that masks can be diffed against XGrammar on the same inputs.
"""
from __future__ import annotations

from typing import Any, Dict

SUPPORTED_TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")


def schema_to_grammar(schema: Dict[str, Any]):
    raise NotImplementedError
