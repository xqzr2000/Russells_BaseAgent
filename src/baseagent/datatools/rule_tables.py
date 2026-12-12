"""Matching records against a table of conditional rules: tested once, called every time.

A rule table is a list of rules (fees, prices, taxes, eligibility), each with condition
fields and an outcome. A condition is one of:

* empty: ``None``, NaN or an empty list -> any value matches (a wildcard);
* a list -> the value must be one of its items;
* a comparison or range string: ``<3``, ``>=5``, ``>5m``, ``3-5``, ``100k-1m``, ``7.7%-8.3%``
  (``k``/``m``/``b`` multiply; ``%`` values compare as percentages); other text must equal
  the value (``immediate``, ``manual``);
* a bool -> the value's truth must match;
* any other scalar -> must equal the value.

Why this exists (DABStep v1-v3 trajectories): the analyst wrote a new matcher for every
question and, now and then, got the wildcard wrong in one field (``[]`` treated as "any" for
one column but not another; a ``wild()`` that knew None but not ``[]``). The method was in a
skill; the slips were in hand-written code. A matcher that is tested here and imported into
the agent's Python session removes that step. Nothing in it is specific to payments.

Functions (all also work on pandas DataFrames of rules):

* ``is_any(condition)``: is this condition a wildcard?
* ``in_range(value, condition)``: a value against a comparison/range string.
* ``matches(record, rule, fields)``: does one rule accept one record?
* ``filter_rules(rules, **values)``: rules whose conditions allow these values, for lookup
  questions like "which rules apply to account_type S and aci C"; fields not named are not
  checked.
* ``match_pairs(records, rules, fields)``: every (record, rule) pair that matches, for
  questions over many records (totals, "what if"). Records with identical values in the
  matched fields are matched once, so thousands of records stay fast.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["filter_rules", "in_range", "is_any", "match_pairs", "matches"]

_SUFFIX = {"k": 1e3, "m": 1e6, "b": 1e9}
_RANGE = re.compile(r"(-?[\d.]+\s*[kmb%]?)\s*-\s*(-?[\d.]+\s*[kmb%]?)")


def _rules_list(rules: Any) -> list[dict]:
    """A list of rule dicts from a list, or from a DataFrame (one rule per row)."""
    if hasattr(rules, "to_dict") and hasattr(rules, "columns"):
        return rules.to_dict("records")
    return list(rules)


def is_any(condition: Any) -> bool:
    """True when the condition places no restriction: None, NaN, or an empty list/tuple/set.
    (Rule data often writes a missing list as ``[]`` even when its documentation says null.)"""
    if condition is None:
        return True
    if isinstance(condition, float) and math.isnan(condition):
        return True
    if isinstance(condition, (list, tuple, set, frozenset)) and len(condition) == 0:
        return True
    return bool(_is_array(condition) and len(condition) == 0)


def _is_array(x: Any) -> bool:
    """A numpy array (not a numpy scalar, which also has a dtype)."""
    return type(x).__name__ == "ndarray"


def _number(text: Any) -> float | None:
    """'5', '100k', '1m', '7.7%' -> 5.0, 100000.0, 1000000.0, 7.7; None if not a number."""
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return float(text)
    t = str(text).strip().lower().replace(" ", "")
    t = t.removesuffix("%")
    mult = 1.0
    if t[-1:] in _SUFFIX:
        mult, t = _SUFFIX[t[-1]], t[:-1]
    try:
        return float(t) * mult
    except ValueError:
        return None


def in_range(value: Any, condition: str) -> bool:
    """A value against a comparison or range string: '<3', '>=5', '>5m', '3-5', '100k-1m',
    '7.7%-8.3%'. Percent ranges compare the value as a percentage (8.0 for 8%, not 0.08).
    Text that isn't a number or range ('immediate', 'manual') must equal the value."""
    cond = str(condition).strip().lower()
    val = _number(value)
    for op in ("<=", ">=", "<", ">"):
        if cond.startswith(op):
            bound = _number(cond[len(op):])
            if val is None or bound is None:
                return str(value).strip().lower() == cond
            return {"<=": val <= bound, ">=": val >= bound, "<": val < bound, ">": val > bound}[op]
    parts = _RANGE.fullmatch(cond)
    if parts and val is not None:
        low, high = _number(parts.group(1)), _number(parts.group(2))
        if low is not None and high is not None:
            return low <= val <= high
    return str(value).strip().lower() == cond


def _accepts(condition: Any, value: Any) -> bool:
    """One condition against one value."""
    if is_any(condition):
        return True
    if isinstance(condition, (list, tuple, set, frozenset)) or _is_array(condition):
        items = list(condition)
        if value in items:
            return True
        # 5812 vs "5812", 1.0 vs 1: compare as numbers when both sides are numbers
        number = _number(value)
        return number is not None and any(_number(i) == number for i in items)
    if isinstance(condition, bool) or isinstance(value, bool):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return False
        return bool(condition) == bool(value)
    if isinstance(condition, str):
        return in_range(value, condition)
    return condition == value or (_number(condition) is not None and _number(condition) == _number(value))


def _field_map(fields: Iterable[str] | Mapping[str, str]) -> dict[str, str]:
    """rule field -> record key. A list means the record uses the rules' field names."""
    if isinstance(fields, Mapping):
        return dict(fields)
    return {f: f for f in fields}


def matches(record: Mapping[str, Any], rule: Mapping[str, Any],
            fields: Iterable[str] | Mapping[str, str]) -> bool:
    """True if every listed condition field of ``rule`` accepts ``record``.

    record: dict-like (a dict or a pandas row) holding the record's value for each field.
    rule: dict-like, field -> condition.
    fields: the condition fields to check: a list (the record uses the same names) or a dict
        {rule field: record key}. Check all of the rule's condition fields, not a subset.
    """
    for rule_field, record_key in _field_map(fields).items():
        if not _accepts(rule.get(rule_field), record[record_key]):
            return False
    return True


def filter_rules(rules: Any, **values: Any) -> Any:
    """The rules whose conditions allow every given value (wildcards included). Fields you
    don't name are not checked: use it for "which rules apply to X" lookups, and
    ``match_pairs`` when every condition of real records must be checked.

    Returns the same kind it was given: a list of dicts, or a filtered DataFrame.

        filter_rules(fees, account_type="S", aci="C")
    """
    if hasattr(rules, "columns"):
        keep = [all(_accepts(row.get(f), v) for f, v in values.items())
                for row in rules.to_dict("records")]
        return rules[keep]
    return [r for r in rules if all(_accepts(r.get(f), v) for f, v in values.items())]


def match_pairs(records: Any, rules: Any, fields: Iterable[str] | Mapping[str, str],
                rule_id: str | None = None) -> Any:
    """Every (record, rule) pair where the rule accepts the record, as a DataFrame with
    columns ``record`` (the records' index label) and ``rule`` (the rule's position in
    ``rules``, or its ``rule_id`` field when given).

    records: a DataFrame with one column per record key in ``fields``.
    rules: a list of rule dicts or a DataFrame.
    fields: {rule field: record column}, or a list when the names are the same.

    Print how many rules each record matched (0 / 1 / 2+) before using the pairs:

        pairs = match_pairs(tx, fees, {"card_scheme": "card_scheme", "aci": "aci", ...}, rule_id="ID")
        print(pairs.groupby("record").size().reindex(tx.index, fill_value=0).value_counts())
    """
    import pandas as pd

    rule_list = _rules_list(rules)
    field_map = _field_map(fields)
    keys = list(field_map.values())
    missing = [k for k in keys if k not in records.columns]
    if missing:
        raise KeyError(f"records have no column(s) {missing}; add them (e.g. monthly values) first")

    def hashable(v: Any) -> Any:
        return tuple(v) if isinstance(v, (list, set)) else v

    signature = records[keys].apply(lambda row: tuple(hashable(v) for v in row), axis=1)
    matched_by_signature: dict[tuple, list] = {}
    for sig in pd.unique(signature):
        record = dict(zip(keys, sig))
        matched_by_signature[sig] = [
            (rule.get(rule_id) if rule_id else position)
            for position, rule in enumerate(rule_list) if matches(record, rule, field_map)
        ]
    rows = [(label, r) for label, sig in signature.items() for r in matched_by_signature[sig]]
    return pd.DataFrame(rows, columns=["record", "rule"])
