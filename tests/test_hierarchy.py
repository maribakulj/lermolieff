"""The official tree: cases that the reading of the notation got wrong, and an exhaustive check when the official expansion is at hand."""
import gzip
import os
from pathlib import Path

import pytest

from lermolieff.hierarchy import SOURCE, ancestors, notation_ancestors, valid


def test_source_is_pinned():
    assert SOURCE["commit"] == "0595358b0e6e1635f254124ca37db49091102614" and SOURCE["licence"] == "CC0-1.0"


def test_doubled_letters_follow_the_tree():
    a = ancestors("48AA9833")
    assert {"48A983", "48AA983", "48A98", "4"} <= a and "48AA98" not in a
    assert "48AA98" in notation_ancestors("48AA9833")  # the reading of 0.1 invented it
    assert {"31A533", "31AA53", "31AA", "31A"} <= ancestors("31AA533")  # two parents
    assert ancestors("11QQ712") == {"1", "11", "11Q", "11Q7", "11Q71", "11Q712", "11QQ712"}


def test_keys_are_hierarchical():
    assert ancestors("25G3(+351)") == {"2", "25", "25G", "25G3", "25G3(+3)", "25G3(+35)", "25G3(+351)"}
    assert valid("25G3(+351)") and valid("31D14(+72)")


def test_names_and_templates():
    assert ancestors("25G21(CHERRY)") == {"2", "25", "25G", "25G2", "25G21", "25G21(CHERRY)"}
    assert valid("25G21(ANY NAME)")
    assert not any(x.endswith("(...)") for x in ancestors("11H(PAUL)"))
    a = ancestors("61B2(PIUS VI)11")
    assert valid("61B2(PIUS VI)11") and {"61B2(PIUS VI)1", "61B2(PIUS VI)", "61B2", "6"} <= a


def test_invalid_codes_take_their_longest_valid_prefix():
    for c in ("41AA", "41AA3", "41CC", "46AA1", "43C133", "44A1(+4)(HAARLEM)"):
        assert not valid(c)
    assert ancestors("41AA3") == {"4", "41", "41AA3"}
    assert ancestors("44A1(+4)(HAARLEM)") == ancestors("44A1(+4)") | {"44A1(+4)(HAARLEM)"}


ALL = Path(os.environ.get("ICONCLASS_DATA", "")) / "all_notations.gz"


@pytest.mark.skipif(not os.environ.get("ICONCLASS_DATA") or not ALL.exists(), reason="set ICONCLASS_DATA to an iconclass/data checkout")
def test_every_official_notation_is_valid():
    """The 1,346,423 notations of the official expansion are valid, except the template 32B35(...) and its 12 keys."""
    missed = [n for n in (line.strip() for line in gzip.open(ALL, "rt")) if not valid(n)]
    assert all("(...)" in c for c in missed) and len(missed) == 13
