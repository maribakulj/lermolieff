"""The Iconclass hierarchy, read from the official tree shipped with the package (iconclass_tree.json.gz, CC0 1.0).

The tree is the base tree of iconclass/data at a pinned commit (see `SOURCE`), 40,720 notations, some with several parents.
On it are read:
- keys `(+…)`: a key is valid on a notation that declares its key set (or whose nearest declaring ancestor does, or the template
  of its name), and a key has the shorter keys for ancestors: `25G3(+351)` has `25G3(+35)` and `25G3(+3)`; a few key sets take a
  name (`43C(+4(BALL))`);
- names: `25G21(CHERRY)` fills the template `25G21(...)`, and a name followed by digits (`61B2(PIUS VI)11`) carries the name
  onto the ancestors that hold the template. Templates `(...)` are walked through but are not codes: never returned;
- compounds `A:B` (split on the colons outside brackets): the compound itself and the ancestors of each part.

A code the tree does not hold is not valid (`valid` is false). Its ancestors are then those of its longest prefix that the tree
holds: `41AA3`, which does not exist, has those of `41A`; `25F23(+9999)`, an undefined key, those of `25F23`. The reading of the notation
(each of the first two digits, a letter or doubled letter, each digit, a bracket as one token) was the only one in 0.1; it
misreads doubled letters (`11HH`, female saints, is a child of `11H`, saints; `11QQ712` is a variant of `11Q712`, and `11QQ`
does not exist) and keys. It stays available as `notation_ancestors`, to compare with the figures of 0.1.
"""

from __future__ import annotations

import gzip
import json
import re
from functools import lru_cache
from pathlib import Path

with gzip.open(Path(__file__).resolve().parent / "iconclass_tree.json.gz", "rt", encoding="utf-8") as _f:
    _TREE = json.load(_f)
SOURCE: dict = _TREE["source"]
_PARENTS: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in _TREE["parents"].items()}
_KEY_OF: dict[str, str] = _TREE["key_of"]
_SUFFIXES: dict[str, frozenset[str]] = {k: frozenset(v) for k, v in _TREE["suffixes"].items()}
_NODES = set(_PARENTS) | {p for ps in _PARENTS.values() for p in ps}
del _TREE

TEMPLATE = "(...)"
KEY = re.compile(r"^(?P<base>.+?)\(\+(?P<suffix>[0-9]+)\)$")
KEY_NAMED = re.compile(r"^(?P<base>.+?)\(\+(?P<suffix>[0-9]+)\((?P<name>[^()]+)\)\)$")  # 43C(+4(BALL)), 25D31(+3(gold))
NAME = re.compile(r"^(?P<base>.+?)\((?P<name>[^()+][^()]*)\)$")
NAME_INSIDE = re.compile(r"^(?P<before>[^()]+)\((?P<name>[^()+][^()]*)\)(?P<after>[0-9]*)$")
PART = re.compile(r"\d\d?[A-Z]{0,2}\d*(?:\([^)]*\)\d*)*")
TOKEN = re.compile(r"\([^)]*\)|[A-Z]{1,2}|\d")


def terms(code: str) -> list[str]:
    """The parts of a compound notation, split on the colons outside brackets, spaces trimmed."""
    parts, depth, cur = [], 0, ""
    for ch in code:
        depth += (ch == "(") - (ch == ")")
        if ch == ":" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def normalise(code: str) -> str:
    """One form per code: spaces trimmed, also around the colons of a compound (`31A : 25F` is `31A:25F`)."""
    return ":".join(terms(code))


def _walk(start: str) -> set[str]:
    seen, stack = set(), [start]
    while stack:
        x = stack.pop()
        if x not in seen:
            seen.add(x)
            stack.extend(_PARENTS.get(x, ()))
    return seen


def _template(code: str) -> str | None:
    """The template a filled name belongs to: 61B2(PIUS VI)11 -> 61B2(...)11, if the tree holds it."""
    m = NAME_INSIDE.match(code)
    t = f"{m['before']}{TEMPLATE}{m['after']}" if m else None
    return t if t in _NODES else None


def _key_set(code: str) -> str | None:
    """The key set declared on the code, else on its name template, else on the nearest declaring ancestor."""
    template = _template(code)
    for c in (code, template):
        if c and c in _KEY_OF:
            return _KEY_OF[c]
    level, seen = [template or code], set()
    while level:
        nxt = []
        for x in level:
            for p in _PARENTS.get(x, ()):
                if p not in seen:
                    seen.add(p)
                    if p in _KEY_OF:
                        return _KEY_OF[p]
                    nxt.append(p)
        level = nxt
    return None


@lru_cache(maxsize=1 << 16)
def _exact(code: str) -> tuple[frozenset[str], bool]:
    """(the code and its ancestors, True) when the tree holds the code (a single part); (the code alone, False) otherwise."""
    if code in _NODES:
        return frozenset({code} | {x for x in _walk(code) if TEMPLATE not in x}), True
    m = KEY.match(code) or KEY_NAMED.match(code)
    if m:
        base, s = m["base"], m["suffix"]
        a, ok = _exact(base)
        suffixes = _SUFFIXES.get(_key_set(base) or "", frozenset()) if ok else frozenset()
        named = m.re is KEY_NAMED
        if (named and ({f"{s}{TEMPLATE}", f"{s}({m['name']})"} & suffixes)) or (not named and s in suffixes):
            shorter = {f"{base}(+{s[:i]})" for i in range(1, len(s) + named) if s[:i] in suffixes}
            return frozenset({x for x in a if TEMPLATE not in x} | shorter | {code}), True
        return frozenset({code}), False
    template = _template(code)
    if template:
        name = f"({NAME_INSIDE.match(code)['name']})"
        return frozenset({code} | {x.replace(TEMPLATE, name) for x in _walk(template)}), True
    return frozenset({code}), False


@lru_cache(maxsize=1 << 16)
def _resolve(code: str) -> tuple[frozenset[str], bool]:
    """_exact, and for a code the tree does not hold, the ancestors of its longest prefix that the tree holds."""
    a, ok = _exact(code)
    if ok:
        return a, True
    for i in range(len(code) - 1, 0, -1):  # a loop, not a recursion: a code thousands of characters long is fine
        a, ok = _exact(code[:i])
        if ok:
            return frozenset(a | {code}), False
    return frozenset({code}), False


@lru_cache(maxsize=1 << 16)
def _ancestors_and_valid(code: str) -> tuple[frozenset[str], bool]:
    code = normalise(code)
    parts = terms(code)
    if len(parts) <= 1:
        return _resolve(code)
    out, ok = {code}, True
    for p in parts:
        a, v = _resolve(p)
        out |= a
        ok &= v
    return frozenset(out), ok


def ancestors(code: str) -> frozenset[str]:
    """The code and all its ancestors in the official tree (templates `(...)` left out)."""
    return _ancestors_and_valid(code)[0]


def valid(code: str) -> bool:
    """Whether the official tree holds the code (every part of a compound)."""
    return _ancestors_and_valid(code)[1]


@lru_cache(maxsize=1 << 16)
def notation_ancestors(code: str) -> frozenset[str]:
    """The reading of 0.1: the prefixes of each part ending on a token; an unreadable code is itself only."""
    code = normalise(code)
    parts = terms(code)
    out = {code}
    if parts and all(PART.fullmatch(p) for p in parts):
        for p in parts:
            cur = ""
            for t in TOKEN.findall(p):
                cur += t
                out.add(cur)
    return frozenset(out)


def readable(code: str) -> bool:
    """Whether the notation can be read token by token (a weaker test than `valid`)."""
    parts = terms(code)
    return bool(parts) and all(PART.fullmatch(p) for p in parts)


def most_specific(codes: list[str]) -> list[str]:
    """Drop every code implied by another one of the list; order kept.

    A code is implied by another when it is one of its ancestors in the tree; a code the tree does not hold is also implied by a
    code it is a prefix of in the reading of the notation: the heads of 0.1 were trained on that reading, and their vocabularies
    hold prefixes that are not codes (`11QQ` beside `11QQ712`).
    """
    codes = list(dict.fromkeys(codes))
    implied: set[str] = set()
    for c in codes:
        implied |= ancestors(c) - {c}
        implied |= {x for x in notation_ancestors(c) - {c} if not valid(x)}
    return [c for c in codes if c not in implied]
