"""Build lermolieff/iconclass_tree.json.gz from a checkout of https://github.com/iconclass/data (CC0 1.0).

Usage: python tools/build_iconclass_tree.py DATA_CHECKOUT COMMIT
Reads notations.txt (each record: N notation, C children, K key set), keys.txt (each key set: K name, S suffixes) and
all_notations.gz (the official expansion). Writes the parents of every notation of notations.txt, the key set declared on a
notation, and the suffixes of each key set. Notations of the official expansion missing from notations.txt (an inconsistency
of the source, 3 at commit 0595358) are attached to their longest prefix present in the tree and listed under "orphans".
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "lermolieff" / "iconclass_tree.json.gz"


def records(path: Path):
    """Records of the iconclass/data text format: `X value` fields, extra values on `; value` lines, records ended by `$`."""
    rec, field = {}, None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line == "$":
            if rec:
                yield rec
            rec, field = {}, None
            continue
        if not line.strip():
            continue
        f, _, v = line.partition(" ")
        if f == ";":
            f = field
        field = f
        rec.setdefault(f, []).append(v)
    if rec:
        yield rec


def main(checkout: str, commit: str) -> None:
    d = Path(checkout)
    parents: dict[str, list[str]] = {}
    key_of: dict[str, str] = {}
    for r in records(d / "notations.txt"):
        n = r["N"][0]
        parents.setdefault(n, [])
        for c in r.get("C", []):
            parents.setdefault(c, [])
            if n not in parents[c]:
                parents[c].append(n)
        if "K" in r:
            key_of[n] = r["K"][0]
    suffixes = {r["K"][0]: sorted(set(r.get("S", []))) for r in records(d / "keys.txt")}
    orphans = {}
    for line in gzip.open(d / "all_notations.gz", "rt", encoding="utf-8"):
        n = line.strip()
        if n in parents or "(" in n or ":" in n:
            continue
        for i in range(len(n) - 1, 0, -1):
            if n[:i] in parents:
                parents[n] = [n[:i]]
                key_of.setdefault(n, key_of.get(n[:i], ""))
                orphans[n] = n[:i]
                break
    sha = {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in ("notations.txt", "keys.txt", "all_notations.gz")}
    out = {"source": {"repository": "https://github.com/iconclass/data", "commit": commit, "licence": "CC0-1.0", "sha256": sha,
                      "orphans": orphans},
           "parents": dict(sorted(parents.items())), "key_of": dict(sorted((k, v) for k, v in key_of.items() if v)),
           "suffixes": dict(sorted(suffixes.items()))}
    with gzip.GzipFile(OUT, "wb", compresslevel=9, mtime=0) as f:  # mtime 0: the same input gives the same bytes
        f.write(json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode())
    print(OUT, len(parents), "notations")


if __name__ == "__main__":
    main(*sys.argv[1:])
