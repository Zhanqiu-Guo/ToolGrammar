"""Grammar IR: a context-free grammar over bytes / Unicode code points.

A grammar is a list of rules; each rule is a list of alternatives; each
alternative is a sequence of elements:

* ``Lit(b"...")``          - exact byte string
* ``CharClass(ranges)``    - one Unicode code point (UTF-8 encoded in the input)
                             in (or, if ``negated``, not in) the inclusive ranges
* ``Ref(rule_id)``         - nonterminal

Repetition is expressed with right-recursive helper rules (``x_star ::= "" | x x_star``);
the parser applies tail-call elimination so these do not grow the stack.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union


@dataclass(frozen=True)
class Lit:
    data: bytes


@dataclass(frozen=True)
class CharClass:
    ranges: Tuple[Tuple[int, int], ...]
    negated: bool = False

    def contains(self, cp: int) -> bool:
        inside = any(lo <= cp <= hi for lo, hi in self.ranges)
        return inside != self.negated

    @property
    def allows_non_ascii(self) -> bool:
        """Can some code point >= 0x80 match? (decides whether a UTF-8 lead byte may start)."""
        if self.negated:
            return not any(lo <= 0x80 and hi >= 0x10FFFF for lo, hi in self.ranges)
        return any(hi >= 0x80 for _, hi in self.ranges)


@dataclass(frozen=True)
class Ref:
    rule: int


@dataclass(frozen=True)
class Repeat:
    """Zero or more ASCII characters from ``cls``, matched in place (e.g. JSON whitespace).

    Inlining ``[ \\n\\r\\t]*`` instead of calling a separate ``ws`` rule keeps the
    continuation inside the current rule, so the Stage 2 cache does not have to treat
    "whitespace followed by anything" as context-dependent.
    """
    cls: CharClass

    def __post_init__(self):
        assert not self.cls.allows_non_ascii, "Repeat supports ASCII classes only"


@dataclass(frozen=True)
class Dispatch:
    """Stage 3 TagDispatch: free text (any bytes) until one of ``triggers`` appears,
    then the matching ``targets[i]`` rule is entered, as if by a ``Ref`` at this
    position. Free text may end at any point (the element is nullable). Matches
    XGrammar's ``TagDispatch``; looping back to free text after a tag is done by
    the target rules ending in a ``Ref`` to the rule that holds this element.
    """
    triggers: Tuple[bytes, ...]
    targets: Tuple[int, ...]

    @property
    def automaton(self) -> "TriggerAutomaton":
        return TriggerAutomaton.get(self.triggers)


class TriggerAutomaton:
    """Aho-Corasick DFA over bytes: ``delta[state][byte]``; ``final[state]`` = trigger index or -1."""

    _cache: Dict[Tuple[bytes, ...], "TriggerAutomaton"] = {}

    @classmethod
    def get(cls, triggers: Tuple[bytes, ...]) -> "TriggerAutomaton":
        if triggers not in cls._cache:
            cls._cache[triggers] = cls(triggers)
        return cls._cache[triggers]

    def __init__(self, triggers: Tuple[bytes, ...]):
        goto: List[Dict[int, int]] = [{}]
        final = [-1]
        for i, t in enumerate(triggers):
            s = 0
            for b in t:
                if b not in goto[s]:
                    goto.append({})
                    final.append(-1)
                    goto[s][b] = len(goto) - 1
                s = goto[s][b]
            if final[s] < 0:
                final[s] = i
        fail = [0] * len(goto)
        delta = [[0] * 256 for _ in goto]
        order = [0]
        for s in order:                                     # BFS
            for b in range(256):
                if b in goto[s]:
                    nxt = goto[s][b]
                    delta[s][b] = nxt
                    if s != 0:
                        fail[nxt] = delta[fail[s]][b]
                    order.append(nxt)
                else:
                    delta[s][b] = delta[fail[s]][b] if s != 0 else 0
        self.delta = delta
        self.final = final
        self.n_states = len(goto)


Element = Union[Lit, CharClass, Ref, Repeat, Dispatch]
Sequence_ = Tuple[Element, ...]


def char_class(spec: str, negated: bool = False) -> CharClass:
    """``char_class("0-9a-f")`` -> CharClass over those code points ("-" literal if last)."""
    ranges, i = [], 0
    while i < len(spec):
        if i + 2 < len(spec) and spec[i + 1] == "-":
            ranges.append((ord(spec[i]), ord(spec[i + 2])))
            i += 3
        else:
            ranges.append((ord(spec[i]), ord(spec[i])))
            i += 1
    return CharClass(tuple(ranges), negated)


class Grammar:
    def __init__(self):
        self.names: List[str] = []
        self.rules: List[List[Sequence_]] = []
        self._by_name: Dict[str, int] = {}
        self.root: int = -1
        # Ids of rules whose body was set, in order. A consumer that mirrors the rules (the C++
        # store) keeps a cursor into this log instead of scanning the whole table.
        self.log: List[int] = []

    def declare(self, name: str) -> int:
        """Reserve a rule id (for recursive rules); fill it later with ``define``."""
        if name in self._by_name:
            return self._by_name[name]
        self._by_name[name] = len(self.rules)
        self.names.append(name)
        self.rules.append([])
        return self._by_name[name]

    def define(self, name: str, alternatives: Sequence[Sequence[Element]]) -> int:
        """Set the body of ``name``. Defining a rule again with the same body changes nothing."""
        rid = self.declare(name)
        body = [tuple(alt) for alt in alternatives]
        if self.rules[rid] != body or not self.rules[rid]:
            self.rules[rid] = body
            self.log.append(rid)
        return rid

    def has(self, name: str) -> bool:
        return name in self._by_name

    def ref(self, name: str) -> Ref:
        return Ref(self._by_name[name])

    # helpers -----------------------------------------------------------------
    def star(self, name: str, element: Element) -> Ref:
        """name ::= "" | element name"""
        if not self.has(name):
            rid = self.declare(name)
            self.rules[rid] = [(), (element, Ref(rid))]
            self.log.append(rid)
        return self.ref(name)

    def optional(self, name: str, seq: Sequence[Element]) -> Ref:
        """name ::= "" | seq"""
        if not self.has(name):
            self.define(name, [(), tuple(seq)])
        return self.ref(name)

    def __str__(self) -> str:
        def el(e: Element) -> str:
            if isinstance(e, Lit):
                return repr(e.data)[1:]
            if isinstance(e, Ref):
                return self.names[e.rule]
            if isinstance(e, Repeat):
                return el(e.cls) + "*"
            if isinstance(e, Dispatch):
                pairs = ", ".join(f"({t!r} -> {self.names[r]})" for t, r in zip(e.triggers, e.targets))
                return f"TagDispatch({pairs})"
            body = "".join(chr(lo) if lo == hi else f"{chr(lo)}-{chr(hi)}" for lo, hi in e.ranges)
            return f"[{'^' if e.negated else ''}{body!r}]"

        lines = []
        for i, alts in enumerate(self.rules):
            rhs = " | ".join(" ".join(el(e) for e in alt) or '""' for alt in alts)
            lines.append(f"{'*' if i == self.root else ''}{self.names[i]} ::= {rhs}")
        return "\n".join(lines)


def reachable(g: Grammar, root: int) -> List[int]:
    """Rule ids reachable from ``root`` (including it), in discovery order."""
    seen, order, stack = {root}, [root], [root]
    while stack:
        r = stack.pop()
        for alt in g.rules[r]:
            for e in alt:
                refs = (e.rule,) if isinstance(e, Ref) else (e.targets if isinstance(e, Dispatch) else ())
                for t in refs:
                    if t not in seen:
                        seen.add(t)
                        order.append(t)
                        stack.append(t)
    return order


ALL_BYTES = (1 << 256) - 1
_CLASS_FIRST: Dict[CharClass, int] = {}


def bytes_mask(byte_values) -> int:
    """Set of byte values as a 256-bit integer (bit b = byte b)."""
    m = 0
    for b in byte_values:
        m |= 1 << b
    return m


def mask_bytes(mask: int) -> List[int]:
    return [b for b in range(256) if mask >> b & 1]


def _class_first(cls: CharClass) -> int:
    """First bytes of a character class: its ASCII members, plus every UTF-8 lead byte
    (C2-F4) if it can match a non-ASCII code point."""
    m = _CLASS_FIRST.get(cls)
    if m is None:
        m = bytes_mask(b for b in range(0x80) if cls.contains(b))
        if cls.allows_non_ascii:
            m |= bytes_mask(range(0xC2, 0xF5))
        _CLASS_FIRST[cls] = m
    return m


def first_follow_masks(g: Grammar, root: Optional[int] = None, rules: Optional[List[int]] = None, seed: int = 0):
    """``first_follow`` with every byte set as a 256-bit integer (``bytes_mask``), as dicts
    ``rule id -> value`` over the rules considered.

    Same sets; unions and subset tests are single integer operations, which makes the two
    fixpoints several times faster than with Python sets. ``rules`` may pass the rules
    reachable from ``root`` if the caller already has them. ``seed`` is FOLLOW(root): with it,
    the FOLLOW sets of a sub-grammar can be computed on their own and united with those of the
    rest (FOLLOW is the least solution of union constraints, so it is additive in its sources).
    The cost depends on the rules considered, not on the size of the rule table.
    """
    if rules is None:
        rules = reachable(g, root) if root is not None else list(range(len(g.rules)))
    nullable = dict.fromkeys(rules, False)
    first = dict.fromkeys(rules, 0)

    def seq_first(seq):
        out = 0
        for e in seq:
            kind = type(e)
            if kind is Ref:
                f, null = first.get(e.rule, 0), nullable.get(e.rule, False)
            elif kind is Lit:
                f, null = 1 << e.data[0], False
            elif kind is Dispatch:
                f, null = ALL_BYTES, True
            elif kind is Repeat:
                f, null = _class_first(e.cls), True
            else:
                f, null = _class_first(e), False
            out |= f
            if not null:
                return out, False
        return out, True

    changed = True
    while changed:
        changed = False
        for r in rules:
            for alt in g.rules[r]:
                f, null = seq_first(alt)
                if f & ~first[r]:
                    first[r] |= f
                    changed = True
                if null and not nullable[r]:
                    nullable[r] = changed = True

    follow = dict.fromkeys(rules, 0)
    if root is not None and root in follow:
        follow[root] = seed
    # (target rule, source rule, constant part, add FOLLOW(source)?) for every reference
    edges = []
    for r in rules:
        for alt in g.rules[r]:
            for i, e in enumerate(alt):
                kind = type(e)
                targets = (e.rule,) if kind is Ref else (e.targets if kind is Dispatch else ())
                if targets:
                    f, null = seq_first(alt[i + 1:])
                    for t in targets:
                        if t in follow:
                            edges.append((t, r, f, null))
    changed = True
    while changed:
        changed = False
        for t, r, f, null in edges:
            add = f | follow[r] if null else f
            if add & ~follow[t]:
                follow[t] |= add
                changed = True
    return first, follow, nullable


def first_follow(g: Grammar, root: Optional[int] = None):
    """Byte-level FIRST / FOLLOW sets and nullability for every rule.

    FIRST of a ``CharClass`` holds its ASCII members plus every UTF-8 lead byte
    (C2-F4) if it can match a non-ASCII code point. FOLLOW(r) over-approximates
    the bytes that can come right after r completes in any real stack (the root
    has an empty FOLLOW; end of input is handled by stop tokens). Used by the
    Stage 2 context expansion. With ``root``, only rules reachable from it are
    considered, so a shared grammar table yields per-grammar FOLLOW sets.

    Returns sets of byte values; ``first_follow_masks`` returns the same sets as integers.
    """
    first, follow, nullable = first_follow_masks(g, root)
    as_set: Dict[int, frozenset] = {}
    n = len(g.rules)

    def conv(masks):
        out = []
        for r in range(n):
            m = masks.get(r, 0)
            if m not in as_set:
                as_set[m] = frozenset(mask_bytes(m))
            out.append(set(as_set[m]))
        return out

    return conv(first), conv(follow), [nullable.get(r, False) for r in range(n)]
