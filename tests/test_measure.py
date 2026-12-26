from lermolieff.hierarchy import ancestors, most_specific, notation_ancestors, terms, valid
from lermolieff.measure import branch_f1, exact, hier_f1


def test_ancestors_simple():
    assert ancestors("25F23") == {"2", "25", "25F", "25F2", "25F23"}


def test_ancestors_bracket_and_key():
    assert {"1", "11", "11H", "11H(JEROME)"} == ancestors("11H(JEROME)")
    assert "31A" in ancestors("31A23(+1)")


def test_compound_keeps_parts():
    a = ancestors("25F23(LION):46A12")
    assert {"25F", "46A", "25F23(LION):46A12"} <= a


def test_unreadable_is_itself():
    assert ancestors("not a code") == {"not a code"}
    assert not valid("not a code")


def test_most_specific():
    assert most_specific(["25F", "25F23", "46A"]) == ["25F23", "46A"]
    assert most_specific(["11H", "11HH(MARY MAGDALENE)"]) == ["11HH(MARY MAGDALENE)"]  # 11HH is a child of 11H
    assert most_specific(["11QQ", "11QQ712"]) == ["11QQ712"]  # a 0.1 vocabulary entry that is not a code
    assert most_specific(["31AA2262", "31AA22626"]) == ["31AA2262", "31AA22626"]  # a prefix, but not a parent in the tree


def test_terms_split_outside_brackets():
    assert terms("25F23(A:B):46A") == ["25F23(A:B)", "46A"]
    assert terms("31A : 25F") == ["31A", "25F"]


def test_spaces_around_colon_read_like_without():
    assert ancestors("31A : 25F") == ancestors("31A:25F")
    assert notation_ancestors("31A : 25F") == notation_ancestors("31A:25F")
    assert exact([["31A : 25F"]], [["31A:25F"]])["f1"] == 1.0


def test_hier_f1():
    assert hier_f1(["25F23"], ["25F23"]) == 1.0
    assert hier_f1(["25F23"], []) == 0.0
    assert 0 < hier_f1(["25F23"], ["25F2"]) < 1


def test_hier_f1_doubled_letter_shares_its_parent():
    # a female saint predicted as a saint: shares 1, 11, 11H in the tree, only 1, 11 in the reading of 0.1
    tree = hier_f1(["11HH(CATHERINE)"], ["11H(PAUL)"])
    notation = hier_f1(["11HH(CATHERINE)"], ["11H(PAUL)"], notation_ancestors)
    assert tree == 2 * 3 / (5 + 4) and notation == 2 * 2 / (4 + 4)


def test_branch_f1():
    assert branch_f1(["31A23", "25F"], ["31A2"], "31A") is not None
    assert branch_f1(["25F"], ["31A2"], "31A") is None
