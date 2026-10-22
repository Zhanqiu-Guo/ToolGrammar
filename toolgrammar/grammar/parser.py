"""Byte-level nondeterministic pushdown parser over the grammar IR.

Parser state = frozenset of *configurations*. A configuration is a stack of
frames positioned at a terminal element (``Lit`` / ``CharClass``), or
``ACCEPT`` once the root rule has completed. Each frame is
``(rule, alt, pos, sub, parent)`` where ``sub`` is the byte offset inside a
``Lit`` or the pending UTF-8 decode state inside a ``CharClass``, and
``parent`` is the caller frame (a persistent linked list, so configurations
share structure and copying a state is O(1)).

Multiple configurations represent grammar nondeterminism (e.g. ``anyOf`` tool
alternatives sharing the prefix ``{"name": "``). A ``Ref`` in tail position
replaces the current frame (tail-call elimination), so right-recursive
repetition rules run in constant stack depth.

UTF-8 is validated like XGrammar: lead bytes C2-F4 only, no overlong forms
(E0 needs A0-BF, F0 needs 90-BF), nothing above U+10FFFF (F4 needs 80-8F);
surrogates (ED A0-BF) are accepted.
"""
from __future__ import annotations

from typing import FrozenSet, Iterable, Optional, Tuple

from .ir import CharClass, Grammar, Lit, Ref

ACCEPT = ("ACCEPT",)
# Stage 2: a frame whose caller is unknown has parent CONTEXT. Completing it yields the
# marker CTX ("ran off the end of the rule; validity now depends on the stack below").
CONTEXT = ("CONTEXT",)
CTX = ("CTX",)
State = FrozenSet[tuple]

# lead byte -> (continuation bytes still needed, allowed range of the *next* byte, code-point bits)
_UTF8_LEAD = {}
for _b in range(0xC2, 0xE0):
    _UTF8_LEAD[_b] = (1, 0x80, 0xBF, _b & 0x1F)
for _b in range(0xE0, 0xF0):
    _UTF8_LEAD[_b] = (2, 0xA0 if _b == 0xE0 else 0x80, 0xBF, _b & 0x0F)
for _b in range(0xF0, 0xF5):
    _UTF8_LEAD[_b] = (3, 0x90 if _b == 0xF0 else 0x80, 0x8F if _b == 0xF4 else 0xBF, _b & 0x07)


class Parser:
    def __init__(self, grammar: Grammar):
        self.g = grammar
        self.seqs = grammar.rules

    # --- epsilon closure -------------------------------------------------------
    def _expand(self, rule: int, alt: int, pos: int, parent, out: set, seen: set) -> None:
        seqs = self.seqs
        while True:
            seq = seqs[rule][alt]
            if pos < len(seq):
                break
            # frame complete: return to caller
            if parent is None:
                out.add(ACCEPT)
                return
            if parent is CONTEXT:
                out.add(CTX)
                return
            rule, alt, pos, _, parent = parent
            pos += 1
        el = seq[pos]
        if type(el) is Ref:
            child_parent = parent if pos == len(seq) - 1 else (rule, alt, pos, 0, parent)
            key = (el.rule, child_parent)
            if key in seen:
                return
            seen.add(key)
            for a in range(len(seqs[el.rule])):
                self._expand(el.rule, a, 0, child_parent, out, seen)
        else:
            out.add((rule, alt, pos, 0, parent))

    def initial_state(self) -> State:
        out: set = set()
        seen: set = set()
        for a in range(len(self.seqs[self.g.root])):
            self._expand(self.g.root, a, 0, None, out, seen)
        return frozenset(out)

    # --- one byte --------------------------------------------------------------
    def step(self, state: Iterable[tuple], byte: int) -> State:
        out: set = set()
        seen: set = set()
        seqs = self.seqs
        for c in state:
            if c is ACCEPT or c is CTX:
                continue
            rule, alt, pos, sub, parent = c
            el = seqs[rule][alt][pos]
            if type(el) is Lit:
                if el.data[sub] == byte:
                    if sub + 1 < len(el.data):
                        out.add((rule, alt, pos, sub + 1, parent))
                    else:
                        self._expand(rule, alt, pos + 1, parent, out, seen)
                continue
            # CharClass
            if sub == 0:
                if byte < 0x80:
                    if el.contains(byte):
                        self._expand(rule, alt, pos + 1, parent, out, seen)
                    continue
                lead = _UTF8_LEAD.get(byte)
                if lead is not None and el.allows_non_ascii:
                    out.add((rule, alt, pos, lead, parent))
                continue
            need, lo, hi, cp = sub
            if not lo <= byte <= hi:
                continue
            cp = (cp << 6) | (byte & 0x3F)
            if need == 1:
                if el.contains(cp):
                    self._expand(rule, alt, pos + 1, parent, out, seen)
            else:
                out.add((rule, alt, pos, (need - 1, 0x80, 0xBF, cp), parent))
        return frozenset(out)

    def step_bytes(self, state: State, data: bytes) -> Optional[State]:
        """Advance over ``data``; None as soon as no configuration survives."""
        for b in data:
            state = self.step(state, b)
            if not state:
                return None
        return state

    @staticmethod
    def can_accept(state: State) -> bool:
        return ACCEPT in state
