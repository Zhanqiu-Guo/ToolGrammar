"""Stage 3: tool calls embedded in free text via structural tags (TagDispatch).

Output format (Llama-3.1 style, same as XGrammar's structural tags)::

    any free text <function=get_weather>{"location": {"city": "Paris"}}</function> more text ...

Free text is unconstrained (any bytes) until the trigger ``<function=`` appears;
then the text must continue with one of the tools' ``name>`` + that tool's
argument JSON (``any_whitespace=True``, as XGrammar) + ``</function>``, after
which free text resumes. The stop token is allowed whenever we are in free text.

Grammar built (``text`` is the root)::

    text   ::= TagDispatch(("<function=" -> group))
    group  ::= wrap_0 | wrap_1 | ...
    wrap_k ::= tag_k text                                 (per tool set: loops back)
    tag_k  ::= "get_weather>" args_k "</function>"        (content-addressed: shared across tool sets)
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from .ir import Dispatch, Grammar, Lit, Ref
from .json_schema import SchemaCompiler, _digest, canonical

TRIGGER = "<function="
BEGIN = "<function={name}>"
END = "</function>"


def build_tag_grammar(g: Grammar, tools: List[Dict[str, Any]], trigger: str = TRIGGER,
                      begin: str = BEGIN, end: str = END,
                      any_whitespace: bool = True) -> Tuple[int, List[int], List[int]]:
    """Add the tag grammar for ``tools`` to ``g``.

    Returns ``(root, tag_rules, args_roots)``: the root rule, and per tool its
    ``tag_k`` rule and argument-grammar root (used for per-tool JIT).
    """
    from toolgrammar.workloads.tool_call import normalize_tool

    comp = SchemaCompiler(g, any_whitespace=any_whitespace)
    fmt = json.dumps([trigger, begin, end, any_whitespace])
    tag_rules, args_roots = [], []
    for tool in tools:
        params = normalize_tool(tool)["parameters"]
        args = comp.value(params)
        b = begin.format(name=tool["name"])
        if not b.startswith(trigger):
            raise ValueError(f"tag begin {b!r} must start with the trigger {trigger!r}")
        name = "tag_" + _digest(fmt + tool["name"] + canonical(params))
        if not g.has(name):
            rest = b[len(trigger):].encode()
            g.define(name, [((Lit(rest),) if rest else ()) + (args, Lit(end.encode()))])
        tag_rules.append(g.ref(name).rule)
        args_roots.append(args.rule)
    key = _digest(fmt + "|".join(g.names[r] for r in tag_rules))
    text = g.declare(f"tagtext_{key}")
    wraps = [g.define(f"tagwrap_{key}_{k}", [(Ref(t), Ref(text))]) for k, t in enumerate(tag_rules)]
    group = g.define(f"taggroup_{key}", [(Ref(w),) for w in wraps])
    g.define(f"tagtext_{key}", [(Dispatch((trigger.encode(),), (group,)),)])
    return text, tag_rules, args_roots
