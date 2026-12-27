"""The official tree: cases that the reading of the notation got wrong, and an exhaustive check when the official expansion is at hand."""
import gzip
import os
from pathlib import Path

import pytest

from lermolieff.hierarchy import SOURCE, ancestors, most_specific, normalise, notation_ancestors, valid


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
    assert ancestors("41AA3") == {"4", "41", "41A", "41AA3"}
    assert ancestors("44A1(+4)(HAARLEM)") == ancestors("44A1(+4)") | {"44A1(+4)(HAARLEM)"}
    # an undefined key invents no shorter key
    assert not valid("25F23(+9999)") and ancestors("25F23(+9999)") == ancestors("25F23") | {"25F23(+9999)"}
    assert ancestors("41AA3(+1)") == {"4", "41", "41A", "41AA3(+1)"}


def test_long_garbage_does_not_recurse():
    c = "25F23" + "1" * 3000
    assert not valid(c) and ancestors(c) == ancestors("25F23") | {c}


def test_filled_name_followed_by_digits_and_key():
    for c in ("61B2(PIUS VI)11(+1)", "61BB2(HURREM SULTAN)1(+522)", "11HH(PAUL)0(+1)"):
        assert valid(c), c
    assert {"61BB2(HURREM SULTAN)1(+52)", "61BB2(HURREM SULTAN)1(+5)", "61BB2"} <= ancestors("61BB2(HURREM SULTAN)1(+522)")


def test_keys_that_take_a_name():
    assert valid("43C(+4(BALL))") and valid("25D31(+3(gold))")
    assert {"25D31", "25D31(+3)"} <= ancestors("25D31(+3(gold))")
    assert not valid("25D31(+7(gold))")


ALL = Path(os.environ.get("ICONCLASS_DATA", "")) / "all_notations.gz"


@pytest.mark.skipif(not os.environ.get("ICONCLASS_DATA") or not ALL.exists(), reason="set ICONCLASS_DATA to an iconclass/data checkout")
def test_every_official_notation_is_valid():
    """The 1,346,423 notations of the official expansion are valid, except the template 32B35(...) and its 12 keys (32B35(...)
    is missing from notations.txt); so is every template once its name is filled in."""
    notations = [line.strip() for line in gzip.open(ALL, "rt")]
    missed = [n for n in notations if not valid(n)]
    assert all(c.startswith("32B35(...)") for c in missed) and len(missed) == 13
    filled = [n.replace("(...)", "(A NAME)") for n in notations if "(...)" in n and not n.startswith("32B35(...)")]
    assert len(filled) > 2000 and [c for c in filled if not valid(c)][:5] == []


def test_repeated_keys_do_not_recurse():
    code = "25F23" + "(+1)" * 1000
    assert not valid(code) and "25F23" in ancestors(code)


def test_iconclass_urls_and_prefixes():
    assert normalise("https://iconclass.org/25F23%28LION%29") == "25F23(LION)"
    assert normalise("iconclass:31A") == "31A"


def test_blank_key_name_is_invalid():
    assert not valid("43C(+4( ))")


def test_most_specific_normalises_and_drops_blanks():
    assert most_specific(["31A : 25F", "", "31A:25F", " 31A"]) == ["31A:25F"]
