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
  matched fields are matched once, so thousands of records stay fast. ``rule_id="ID"`` names
  the rule column ``ID``; ``rule_cols`` and ``record_cols`` carry rule fields and record
  columns into the result (DABStep v4/v4r: 14 questions read rule IDs as list positions and
  took every amount from the next rule).
* ``add_monthly_metrics(records, by, amount, flag, rate_by)``: each record's calendar-month
  volume and flagged rate for its group, the rate **in percent**, ready for ``match_pairs``.

Percent conditions (``7.7%-8.3%``, ``<7.2%``) take percentages: 8.08 for 8.08%. A value
between 0 and 1 against one of them raises ``ValueError``, because it is almost always a
fraction (0.0808) that would otherwise match the wrong rules without any error (DABStep v4:
1689 and 1789 compared 0.0808 with ``<7.2%``, true). A level that really is under 1% can be
passed as text with its sign: ``"0.5%"``.

A record's value for a field is one value, never a list. A list (``account_type`` given as
``["H"]``) raises ``ValueError``: it used to equal no item of any rule's list, so only the
wildcard rules matched and the answer came out short with no error (DABStep v5: 1744 found
68 fee IDs where there were 86).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["add_monthly_metrics", "filter_rules", "in_range", "is_any", "match_pairs", "matches"]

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


def _check_percent(value: Any, condition: str) -> None:
    """Refuse a fraction (0 < |value| <= 1) compared with a percent condition: it would be read
    as 0.08%, not 8%, and match the wrong rules silently. Text with a % sign is taken as given."""
    if "%" not in condition or (isinstance(value, str) and "%" in value):
        return
    val = _number(value)
    if val is not None and 0 < abs(val) <= 1:
        raise ValueError(
            f"{value!r} against the percent condition {condition!r}: percent conditions take "
            f"percentages (8.08 for 8.08%), and {value!r} looks like a fraction. Multiply it by "
            f"100 (add_monthly_metrics returns percentages), or, if the level really is under "
            f"1%, pass it as text with its sign, e.g. '{val:g}%'.")


def in_range(value: Any, condition: str) -> bool:
    """A value against a comparison or range string: '<3', '>=5', '>5m', '3-5', '100k-1m',
    '7.7%-8.3%'. Percent conditions compare the value as a percentage (8.0 for 8%); a value
    between 0 and 1 raises ValueError (it is almost always a fraction; pass '0.5%' as text if
    it really is under 1%). Text that isn't a number or range ('immediate', 'manual') must
    equal the value."""
    cond = str(condition).strip().lower()
    _check_percent(value, cond)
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


def _check_single(value: Any, field: str | None = None) -> None:
    """Refuse a list, tuple, set or array as a record's value: a record has one value per
    field, and a list equals no item of a rule's list, so only wildcard rules would match."""
    if isinstance(value, (list, tuple, set, frozenset)) or _is_array(value):
        where = f" for {field!r}" if field else ""
        raise ValueError(
            f"a record's value{where} must be one value, not a list ({value!r}): a list matches "
            f"only the rules where the field is empty, with no error. Pass the value itself "
            f"('H', not ['H']); for an entity with several values, match once per value.")


def _accepts(condition: Any, value: Any) -> bool:
    """One condition against one value."""
    _check_single(value)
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
        _check_single(record[record_key], record_key)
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
        for field, value in values.items():
            _check_single(value, field)
        keep = [all(_accepts(row.get(f), v) for f, v in values.items())
                for row in rules.to_dict("records")]
        return rules[keep]
    for field, value in values.items():
        _check_single(value, field)
    return [r for r in rules if all(_accepts(r.get(f), v) for f, v in values.items())]


def _check_output_names(rule_id: str | None, rule_cols: list[str], record_cols: list[str]) -> None:
    """Refuse a match_pairs output in which two columns would share a name: the later one
    would overwrite the earlier and the frame would look right with the wrong values."""
    sources: dict[str, list[str]] = {"record": ["the record index"]}
    sources.setdefault(rule_id or "rule_position", []).append(
        "rule_id" if rule_id else "the rule position")
    for col in rule_cols:
        if col != rule_id:
            sources.setdefault(col, []).append("rule_cols")
    for col in record_cols:
        sources.setdefault(col, []).append("record_cols")
    clashes = {name: where for name, where in sources.items() if len(where) > 1}
    if clashes:
        detail = "; ".join(f"{name!r} from {' and '.join(where)}" for name, where in clashes.items())
        copies = ", ".join(f"tx_{name}=records[{name!r}]" for name in clashes)
        raise ValueError(
            f"match_pairs would make two columns with the same name ({detail}), and one would "
            f"silently replace the other. Give the record's side its own name: "
            f"records = records.assign({copies}), then pass the tx_ name(s) in record_cols. "
            f"fields stays as it is.")


def match_pairs(records: Any, rules: Any, fields: Iterable[str] | Mapping[str, str],
                rule_id: str | None = None, rule_cols: Iterable[str] = (),
                record_cols: Iterable[str] = ()) -> Any:
    """Every (record, rule) pair where the rule accepts the record, as a DataFrame with:

    * ``record``: the record's index label;
    * the rule: with ``rule_id="ID"`` a column named ``ID`` holding each rule's ID value;
      without ``rule_id`` a column ``rule_position``, the rule's position in ``rules``.
      An ID is not a position: never index the rules list with it (``rules[ID]`` is a
      different rule). Ask for the rule's fields with ``rule_cols`` instead;
    * ``rule_cols``: these fields of the matched rule, one column each (e.g. the amounts a
      rule charges), so nothing has to be looked up afterwards;
    * ``record_cols``: these columns of the record (e.g. its amount).

    Each record column in ``fields`` holds one value per record, never a list (``"H"``, not
    ``["H"]``): a list raises ValueError.

    Every output column needs its own name: a field asked for from both the rule and the
    record (``aci`` in both ``rule_cols`` and ``record_cols``) raises ValueError instead of
    one silently replacing the other. Give the record's side its own name first, e.g.
    ``tx.assign(tx_aci=tx["aci"])`` with ``record_cols=["tx_aci"]``.

    records: a DataFrame with one column per record key in ``fields``. Every row needs its own
        index label, because ``record`` is how the pairs are told apart: repeated labels (copies of
        the same rows joined with ``pd.concat``) raise ValueError. Use ``ignore_index=True``.
    rules: a list of rule dicts or a DataFrame.
    fields: {rule field: record column}, or a list when the names are the same.

    Print how many rules each record matched (0 / 1 / 2+) before using the pairs:

        pairs = match_pairs(tx, fees, fields, rule_id="ID", rule_cols=["fixed_amount", "rate"],
                            record_cols=["eur_amount"])
        print(pairs.groupby("record").size().reindex(tx.index, fill_value=0).value_counts())
        pairs["fee"] = pairs.fixed_amount + pairs.rate * pairs.eur_amount / 10000
    """
    import pandas as pd

    rule_list = _rules_list(rules)
    field_map = _field_map(fields)
    keys = list(field_map.values())
    rule_cols, record_cols = list(rule_cols), list(record_cols)
    if rule_id is not None and rule_list and not any(rule_id in rule for rule in rule_list):
        # Live lesson, Dec 23: rule_id=276 matched every rule and gave a column named 276 without a word.
        raise ValueError(f"rule_id={rule_id!r} isn't a field of the rules. It is the NAME of their ID field, e.g. "
                         'rule_id="ID"; it doesn\'t select one rule. For one rule, keep its rows afterwards: '
                         'pairs[pairs["ID"] == 276].')
    _check_output_names(rule_id, rule_cols, record_cols)
    missing = [k for k in [*keys, *record_cols] if k not in records.columns]
    if missing:
        raise KeyError(f"records have no column(s) {missing}; add them (e.g. monthly values) first")

    if not records.index.is_unique:
        # Live lesson, Dec 23 (seven copies of 94 payments, one per ACI): with record_cols this
        # crashed inside pandas; without, seven different records came out as one.
        repeated = int(records.index.duplicated().sum())
        raise ValueError(f"records has {repeated} repeated row labels, so different records would look like one in "
                         "the result. Give every row its own label first: pd.concat(..., ignore_index=True) or "
                         "records.reset_index(drop=True). Keep the original label in a column if you need it.")

    for key in dict.fromkeys(keys):
        if records[key].dtype == object:  # only an object column can hold lists
            for value in records[key]:
                _check_single(value, key)

    signature = records[keys].apply(tuple, axis=1)
    matched_by_signature: dict[tuple, list] = {}
    for sig in pd.unique(signature):
        record = dict(zip(keys, sig))
        matched_by_signature[sig] = [
            position for position, rule in enumerate(rule_list) if matches(record, rule, field_map)
        ]
    rows = [(label, pos) for label, sig in signature.items() for pos in matched_by_signature[sig]]
    labels = [label for label, _ in rows]
    positions = [pos for _, pos in rows]
    out = pd.DataFrame({"record": pd.Series(labels, dtype=records.index.dtype if rows else object)})
    if rule_id:
        out[rule_id] = [rule_list[pos].get(rule_id) for pos in positions]
    else:
        out["rule_position"] = positions
    for col in rule_cols:
        if col != rule_id:
            out[col] = [rule_list[pos].get(col) for pos in positions]
    for col in record_cols:
        out[col] = records[col].loc[labels].to_numpy() if rows else []
    return out


def add_monthly_metrics(records: Any, by: str | list[str], amount: str, flag: str, rate_by: str, *,
                        month: str | None = None, date: str | None = None,
                        year: str = "year", day_of_year: str = "day_of_year",
                        volume_col: str = "monthly_volume",
                        rate_col: str = "monthly_fraud_level") -> Any:
    """A copy of ``records`` with each record's calendar-month figures for its group added:

    * ``volume_col``: the group's total ``amount`` in that month;
    * ``rate_col``: the group's flagged share in that month, **in percent** (8.08 for 8.08%),
      the unit percent conditions in rule tables use. ``rate_by="value"``: flagged amount /
      amount; ``rate_by="count"``: flagged records / records. Which one is a definition: take
      it from the data's documentation (e.g. "ratio of fraudulent volume to total volume" is
      ``"value"``).

    Call it on the **full** table, before filtering to the day, merchant or rows the question
    asks about: a month's figures come from all of that month's records, not from the rows
    you keep.

    by: the group column(s), e.g. ``"merchant"``. amount: the value column. flag: a boolean
    column (e.g. a fraud flag). The month comes from ``month`` (a column of month numbers;
    default: a ``month`` column if the table has one), else ``date`` (a date column), else
    ``year`` + ``day_of_year`` (1 = 1 January). With a ``year`` column the groups are
    per year and month.

        tx = add_monthly_metrics(payments, "merchant", "eur_amount", "has_fraudulent_dispute",
                                 rate_by="value")
        day = tx[(tx.merchant == "M") & (tx.day_of_year == 100)]
        pairs = match_pairs(day, fees, fields, rule_id="ID")
    """
    import pandas as pd

    if rate_by not in ("value", "count"):
        raise ValueError('rate_by must be "value" (flagged amount / amount) or "count" '
                         '(flagged records / records): take it from the documentation')
    out = records.copy()
    if month is None and date is None and "month" in out.columns:
        month = "month"
    if month is not None:
        month_col = month
    elif date is not None:
        out["month"] = pd.to_datetime(out[date]).dt.month
        month_col = "month"
    else:
        missing = [c for c in (year, day_of_year) if c not in out.columns]
        if missing:
            raise KeyError(f"records have no column(s) {missing}: pass month= (month numbers) "
                           f"or date= (a date column)")
        start = pd.to_datetime(out[year].astype(int).astype(str) + "-01-01")
        out["month"] = (start + pd.to_timedelta(out[day_of_year].astype(int) - 1, unit="D")).dt.month
        month_col = "month"

    keys = [by] if isinstance(by, str) else list(by)
    if year in out.columns and year not in keys:
        keys.append(year)
    keys.append(month_col)
    groups = [out[k] for k in keys]
    flagged = out[flag].fillna(False).astype(bool)
    volume = out[amount].groupby(groups).transform("sum")
    if rate_by == "value":
        share = out[amount].where(flagged, 0.0).groupby(groups).transform("sum") / volume
    else:
        share = flagged.astype(float).groupby(groups).transform("mean")
    out[volume_col] = volume
    out[rate_col] = (share * 100).fillna(0.0)
    return out
