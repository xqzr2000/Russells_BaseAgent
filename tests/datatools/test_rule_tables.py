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
    add_monthly_metrics,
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
    got = pairs.groupby("record")["ID"].apply(list).to_dict()
    assert got == {"a": [1, 2, 4], "b": [3, 4], "c": [1, 2, 4], "d": [4]}
    # rule positions when no id field is given
    assert match_pairs(records.loc[["d"]], RULES, ["kind", "code", "flag", "band"])["rule_position"].tolist() == [3]


def test_match_pairs_says_which_record_columns_are_missing():
    with pytest.raises(KeyError, match="monthly_volume"):
        match_pairs(pd.DataFrame({"kind": ["S"]}), RULES, {"kind": "kind", "band": "monthly_volume"})


def test_rules_from_a_dataframe_with_nan_for_none():
    frame = pd.DataFrame(RULES)  # pandas may keep None or turn it into NaN
    assert frame.loc[0, "flag"] is None or math.isnan(frame.loc[0, "flag"])
    frame["band"] = frame["band"].astype(object).where(frame["band"].notna(), float("nan"))
    records = pd.DataFrame({"kind": ["S"], "code": [10], "flag": [True], "band": [2]})
    assert match_pairs(records, frame, ["kind", "code", "flag", "band"], rule_id="ID")["ID"].tolist() == [1, 2, 4]


# --- percent conditions and monthly metrics (DABStep v4: 1689, 1789) ------------------------
# v4 passed the monthly fraud level as a fraction (0.0808) and the helpers compared it with
# "<7.2%" as 0.0808 < 7.2: true, the wrong rules, no error.

@pytest.mark.parametrize("value", [0.0808, 0.5, 1, np.float64(0.0772), "0.08"])
def test_a_fraction_against_a_percent_condition_raises(value):
    with pytest.raises(ValueError, match="looks like a fraction"):
        in_range(value, "<7.2%")


@pytest.mark.parametrize("value, condition, expected", [
    (8.08, "7.7%-8.3%", True), (8.08, "<7.2%", False), (0, "<7.2%", True), (0.0, ">8.3%", False),
    ("0.5%", "<7.2%", True), ("8.08%", "7.7%-8.3%", True), (0.08, "<3", True),  # no % sign: no check
])
def test_percentages_zero_and_signed_text_pass(value, condition, expected):
    assert in_range(value, condition) is expected


def test_match_pairs_refuses_a_fraction_instead_of_matching_the_wrong_rules():
    rules = [{"ID": 1, "level": "<7.2%"}, {"ID": 2, "level": "7.7%-8.3%"}]
    with pytest.raises(ValueError, match="looks like a fraction"):
        match_pairs(pd.DataFrame({"level": [0.0808]}), rules, ["level"], rule_id="ID")
    assert match_pairs(pd.DataFrame({"level": [8.08]}), rules, ["level"], rule_id="ID").ID.tolist() == [2]


def _orders():
    # shop A: January 300 of 1000 flagged by value (30%), 1 of 3 by count; February nothing flagged
    # shop B: January 50 of 100 (50%); day 32 is 1 February
    return pd.DataFrame({
        "shop": ["A", "A", "A", "A", "B", "B"],
        "year": [2023] * 6,
        "day_of_year": [1, 15, 31, 32, 10, 20],
        "amount": [300.0, 200.0, 500.0, 40.0, 50.0, 50.0],
        "flagged": [True, False, False, False, True, False],
    })


def test_add_monthly_metrics_by_value_in_percent():
    out = add_monthly_metrics(_orders(), "shop", "amount", "flagged", rate_by="value")
    assert out.month.tolist() == [1, 1, 1, 2, 1, 1]
    assert out.monthly_volume.tolist() == [1000.0, 1000.0, 1000.0, 40.0, 100.0, 100.0]
    assert out.monthly_fraud_level.tolist() == pytest.approx([30, 30, 30, 0, 50, 50])


def test_add_monthly_metrics_by_count_and_custom_names():
    out = add_monthly_metrics(_orders(), "shop", "amount", "flagged", rate_by="count",
                              volume_col="vol", rate_col="rate")
    assert out.rate.tolist() == pytest.approx([100 / 3] * 3 + [0, 50, 50])
    assert "vol" in out and "monthly_fraud_level" not in out


def test_add_monthly_metrics_uses_the_whole_month_not_the_rows_kept_later():
    out = add_monthly_metrics(_orders(), "shop", "amount", "flagged", rate_by="value")
    day = out[(out.shop == "A") & (out.day_of_year == 15)]  # filter after, as the docstring says
    assert day.monthly_volume.iloc[0] == 1000.0 and day.monthly_fraud_level.iloc[0] == pytest.approx(30)


def test_add_monthly_metrics_month_from_a_month_or_date_column():
    orders = _orders()
    orders["when"] = pd.to_datetime("2023-01-01") + pd.to_timedelta(orders.day_of_year - 1, unit="D")
    by_date = add_monthly_metrics(orders.drop(columns=["year", "day_of_year"]), "shop", "amount",
                                  "flagged", rate_by="value", date="when")
    assert by_date.monthly_fraud_level.tolist() == pytest.approx([30, 30, 30, 0, 50, 50])
    orders["month"] = by_date["month"]
    assert add_monthly_metrics(orders, "shop", "amount", "flagged", rate_by="value").month.tolist() == [1, 1, 1, 2, 1, 1]


def test_add_monthly_metrics_asks_for_the_rate_definition():
    with pytest.raises(ValueError, match="documentation"):
        add_monthly_metrics(_orders(), "shop", "amount", "flagged", rate_by="ratio")
    with pytest.raises(KeyError, match="month="):
        add_monthly_metrics(_orders().drop(columns=["day_of_year"]), "shop", "amount", "flagged", rate_by="value")


# --- reading match_pairs output (DABStep v4/v4r: 1731, 1851, 1757 and 11 more) ---------------
# With rule_id="ID" the old "rule" column held IDs; agents then wrote rules[int(i)], a position,
# and took every amount from the next rule.

PRICED = [
    {"ID": 1, "kind": ["S"], "fixed": 0.10, "rate": 10},
    {"ID": 2, "kind": [], "fixed": 0.20, "rate": 20},
    {"ID": 3, "kind": ["R"], "fixed": 0.30, "rate": 30},
]


def test_match_pairs_names_the_rule_column_after_rule_id():
    records = pd.DataFrame({"kind": ["S", "R"], "amount": [100.0, 200.0]}, index=["a", "b"])
    pairs = match_pairs(records, PRICED, ["kind"], rule_id="ID")
    assert list(pairs.columns) == ["record", "ID"] and pairs.ID.tolist() == [1, 2, 2, 3]
    assert list(match_pairs(records, PRICED, ["kind"]).columns) == ["record", "rule_position"]


def test_match_pairs_carries_rule_and_record_columns():
    records = pd.DataFrame({"kind": ["S", "R"], "amount": [100.0, 200.0]}, index=["a", "b"])
    pairs = match_pairs(records, PRICED, ["kind"], rule_id="ID", rule_cols=["fixed", "rate"],
                        record_cols=["amount"])
    assert pairs.fixed.tolist() == [0.10, 0.20, 0.20, 0.30] and pairs.amount.tolist() == [100.0, 100.0, 200.0, 200.0]
    fee = (pairs.fixed + pairs.rate * pairs.amount / 10000).sum()
    assert fee == pytest.approx(0.10 + 0.1 + 0.20 + 0.2 + 0.20 + 0.4 + 0.30 + 0.6)
    # the same from a DataFrame of rules, and with no matches at all
    assert match_pairs(records, pd.DataFrame(PRICED), ["kind"], rule_id="ID", rule_cols=["rate"]).rate.tolist() == [10, 20, 20, 30]
    none = match_pairs(pd.DataFrame({"kind": ["S"], "amount": [1.0]}), [PRICED[2]], ["kind"], rule_id="ID",
                       rule_cols=["rate"], record_cols=["amount"])
    assert none.empty and list(none.columns) == ["record", "ID", "rate", "amount"]
    with pytest.raises(KeyError, match="no column"):
        match_pairs(records, PRICED, ["kind"], record_cols=["missing"])


# --- output column collisions (review II, 7) ---------------------------------------------------
# DABStep rules and payments share aci, card_scheme and is_credit: asking for one from both
# sides used to keep the record's value under the rule's name, with no error.

def test_match_pairs_refuses_a_field_asked_for_from_both_sides():
    records = pd.DataFrame({"kind": ["S", "R"], "rate": [1, 2]})
    with pytest.raises(ValueError, match=r"'rate' from rule_cols and record_cols"):
        match_pairs(records, PRICED, ["kind"], rule_id="ID", rule_cols=["rate"], record_cols=["rate"])
    # the fix the message names: give the record's side its own name
    renamed = records.assign(tx_rate=records["rate"])
    pairs = match_pairs(renamed, PRICED, ["kind"], rule_id="ID", rule_cols=["rate"], record_cols=["tx_rate"])
    assert pairs.rate.tolist() == [10, 20, 20, 30] and pairs.tx_rate.tolist() == [1, 1, 2, 2]


@pytest.mark.parametrize("rule_id, rule_cols, record_cols, name", [
    ("ID", [], ["ID"], "ID"),                       # a record column named like the rule ID
    (None, [], ["rule_position"], "rule_position"),
    (None, ["record"], [], "record"),               # the reserved record-index column
    (None, [], ["record"], "record"),
    (None, ["rule_position"], [], "rule_position"),
])
def test_match_pairs_refuses_reserved_and_id_names(rule_id, rule_cols, record_cols, name):
    records = pd.DataFrame({"kind": ["S"], "ID": [9], "record": [0], "rule_position": [5]})
    rules = [{**r, "record": 1, "rule_position": 2} for r in PRICED]
    with pytest.raises(ValueError, match=repr(name)):
        match_pairs(records, rules, ["kind"], rule_id=rule_id, rule_cols=rule_cols, record_cols=record_cols)


def test_match_pairs_rule_id_in_rule_cols_is_not_a_clash():
    records = pd.DataFrame({"kind": ["S"]})
    pairs = match_pairs(records, PRICED, ["kind"], rule_id="ID", rule_cols=["ID", "rate"])
    assert list(pairs.columns) == ["record", "ID", "rate"] and pairs.ID.tolist() == [1, 2]


def test_match_pairs_clash_message_names_every_clashing_column():
    records = pd.DataFrame({"kind": ["S"], "rate": [1], "label": ["x"]})
    with pytest.raises(ValueError) as err:
        match_pairs(records, PRICED, ["kind"], rule_id="ID", rule_cols=["rate", "label"],
                    record_cols=["rate", "label"])
    assert "tx_rate=records['rate']" in str(err.value) and "tx_label=records['label']" in str(err.value)


# --- a list where a record's value belongs (DABStep v5, question 1744) -------------------------
# account_type given as ['H'] per record equalled no item of any rule's list, so only the
# wildcard rules matched: 68 fee IDs where there were 86, and no error.

LISTED = [{"ID": 1, "kind": ["H", "R"]}, {"ID": 2, "kind": []}, {"ID": 3, "kind": ["S"]}]


def test_match_pairs_refuses_a_list_as_a_record_value():
    records = pd.DataFrame({"kind": [["H"]] * 2})
    with pytest.raises(ValueError, match=r"value for 'kind' must be one value, not a list"):
        match_pairs(records, LISTED, ["kind"], rule_id="ID")
    plain = pd.DataFrame({"kind": ["H", "H"]})
    assert match_pairs(plain, LISTED, ["kind"], rule_id="ID").ID.tolist() == [1, 2, 1, 2]


@pytest.mark.parametrize("value", [["H"], ("H",), {"H"}, np.array(["H"])])
def test_filter_rules_and_matches_refuse_a_list_value(value):
    with pytest.raises(ValueError, match="must be one value, not a list"):
        filter_rules(LISTED, kind=value)
    with pytest.raises(ValueError, match="must be one value, not a list"):
        matches({"kind": value}, LISTED[0], ["kind"])
    assert [r["ID"] for r in filter_rules(LISTED, kind="H")] == [1, 2]


@pytest.mark.parametrize("record_cols", [[], ["amount"]])
def test_match_pairs_refuses_repeated_row_labels(record_cols):
    """Copies of the same rows, one per scenario: with one label for all copies, a sum per record
    would add the scenarios together."""
    records = pd.DataFrame({"kind": ["S", "R"], "amount": [100.0, 200.0]})
    copies = [records.assign(scenario=name) for name in "ABC"]
    rules = [{"ID": 1, "kind": ["S"]}, {"ID": 2, "kind": []}]
    with pytest.raises(ValueError, match="4 repeated row labels.*ignore_index=True"):
        match_pairs(pd.concat(copies), rules, ["kind"], rule_id="ID", record_cols=record_cols)
    pairs = match_pairs(pd.concat(copies, ignore_index=True), rules, ["kind"], rule_id="ID",
                        record_cols=["scenario", *record_cols])
    assert pairs.groupby("record").size().tolist() == [2, 1] * 3
    assert pairs.groupby("scenario").size().to_dict() == {"A": 3, "B": 3, "C": 3}


def test_match_pairs_refuses_one_rules_id_as_the_name_of_the_id_field():
    """Live lesson, Dec 23: rule_id=276 matched every rule and gave a column named 276."""
    records, rules = pd.DataFrame({"aci": ["A"]}), [{"ID": 276, "aci": ["A"]}, {"ID": 7, "aci": []}]
    with pytest.raises(ValueError, match="NAME of their ID field"):
        match_pairs(records, rules, ["aci"], rule_id=276)
    assert list(match_pairs(records, rules, ["aci"], rule_id="ID")["ID"]) == [276, 7]
    assert match_pairs(records, [], ["aci"], rule_id="ID").empty
