"""The rule-table helpers: wildcards, lists, ranges, flags, and pairs over many records.

The cases come from the DABStep v1-v3 trajectories, where hand-written matchers went wrong:
``[]`` read as "matches nothing" in one field but not another, a ``wild()`` that knew None but
not ``[]``, and ranges compared as text. The data here is made up; nothing is from DABStep.
"""

import math

import numpy as np
import pandas as pd
import pytest

from baseagent.datatools.rule_tables import (
    filter_rules,
    in_range,
    is_any,
    match_pairs,
    matches,
)


@pytest.mark.parametrize("condition", [None, float("nan"), [], (), set(), np.array([])])
def test_empty_conditions_are_wildcards(condition):
    assert is_any(condition)


@pytest.mark.parametrize("condition", [["A"], 0, 0.0, False, "", "<3", np.float64(0.0)])
def test_real_conditions_are_not_wildcards(condition):
    assert not is_any(condition)


@pytest.mark.parametrize("value, condition, expected", [
    (1, "<3", True), (3, "<3", False), (3, "<=3", True), (7, ">5", True), ("7", ">5", True),
    (6e6, ">5m", True), (4e6, ">5m", False), (2e5, "100k-1m", True), (2e6, "100k-1m", False),
    (8.0, "7.7%-8.3%", True), (9.1, "7.7%-8.3%", False), (4, "3-5", True),
    ("immediate", "immediate", True), ("manual", "immediate", False), ("immediate", "<3", False),
])
def test_in_range(value, condition, expected):
    assert in_range(value, condition) is expected


RULES = [
    {"ID": 1, "kind": [], "code": [10, 20], "flag": None, "band": None},
    {"ID": 2, "kind": ["S", "R"], "code": [], "flag": True, "band": "<3"},
    {"ID": 3, "kind": ["R"], "code": [30], "flag": False, "band": "100k-1m"},
    {"ID": 4, "kind": None, "code": None, "flag": None, "band": None},
]


def test_matches_checks_every_field_and_treats_empty_as_any():
    record = {"kind": "S", "code": 10, "flag": True, "band": 2}
    fields = ["kind", "code", "flag", "band"]
    assert [r["ID"] for r in RULES if matches(record, r, fields)] == [1, 2, 4]
    # a dict maps rule fields to differently named record keys
    renamed = {"k": "S", "c": 10, "f": True, "b": 2}
    mapping = {"kind": "k", "code": "c", "flag": "f", "band": "b"}
    assert [r["ID"] for r in RULES if matches(renamed, r, mapping)] == [1, 2, 4]


def test_filter_rules_keeps_wildcards_in_every_named_field():
    # v3 task 1347: [] was "any" for one field and "nothing" for the other in the same query
    assert [r["ID"] for r in filter_rules(RULES, kind="S", code=20)] == [1, 2, 4]
    assert [r["ID"] for r in filter_rules(RULES, kind="R")] == [1, 2, 3, 4]
    frame = pd.DataFrame(RULES)
    assert frame.pipe(filter_rules, kind="S", code=20)["ID"].tolist() == [1, 2, 4]


def test_numbers_match_whatever_type_they_are_stored_as():
    assert filter_rules(RULES, code="20")[0]["ID"] == 1
    assert matches({"code": 30.0}, RULES[2], ["code"])


def test_flags_stored_as_floats_or_bools():
    rule = {"intracountry": 0.0}
    assert matches({"intracountry": False}, rule, ["intracountry"])
    assert not matches({"intracountry": True}, rule, ["intracountry"])
    assert matches({"intracountry": True}, {"intracountry": 1.0}, ["intracountry"])
    assert not matches({"flag": None}, {"flag": True}, ["flag"])  # unknown value, real condition


def test_match_pairs_over_records_with_repeated_values():
    records = pd.DataFrame({"kind": ["S", "R", "S", "X"], "code": [10, 30, 10, 99],
                            "flag": [True, False, True, False], "band": [2, 2e5, 2, 5]},
                           index=["a", "b", "c", "d"])
    pairs = match_pairs(records, RULES, ["kind", "code", "flag", "band"], rule_id="ID")
    got = pairs.groupby("record")["rule"].apply(list).to_dict()
    assert got == {"a": [1, 2, 4], "b": [3, 4], "c": [1, 2, 4], "d": [4]}
    # rule positions when no id field is given
    assert match_pairs(records.loc[["d"]], RULES, ["kind", "code", "flag", "band"])["rule"].tolist() == [3]


def test_match_pairs_says_which_record_columns_are_missing():
    with pytest.raises(KeyError, match="monthly_volume"):
        match_pairs(pd.DataFrame({"kind": ["S"]}), RULES, {"kind": "kind", "band": "monthly_volume"})


def test_rules_from_a_dataframe_with_nan_for_none():
    frame = pd.DataFrame(RULES)  # pandas may keep None or turn it into NaN
    assert frame.loc[0, "flag"] is None or math.isnan(frame.loc[0, "flag"])
    frame["band"] = frame["band"].astype(object).where(frame["band"].notna(), float("nan"))
    records = pd.DataFrame({"kind": ["S"], "code": [10], "flag": [True], "band": [2]})
    assert match_pairs(records, frame, ["kind", "code", "flag", "band"], rule_id="ID")["rule"].tolist() == [1, 2, 4]
