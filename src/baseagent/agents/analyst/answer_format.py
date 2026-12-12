"""Answer formats: read a question's guidelines, check an answer's shape and its evidence.

Built from the 38 guideline patterns of the 450 DABStep tasks (2026-12-09), which come in
a few shapes: a number (rounded to N decimals, maybe a percentage), a comma-separated
list, ``name:fee``, a sorted ``[group: amount, ]`` list, one letter or ``X. Y``, yes/no,
and a single name or code. Every guideline also allows exactly ``Not Applicable``.

Nothing here is specific to payments: any question with format guidelines like these is
checked the same way. Guidelines no rule recognises are left unchecked, and say so.

Two checks:

* ``check_format(answer, rule)``: problems with the answer's shape, e.g. too many decimals.
* ``missing_evidence(answer, rule, evidence)``: the parts of the answer (numbers, names)
  that no tool output shows, e.g. a number that nothing printed rounds to.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

NOT_APPLICABLE = "Not Applicable"
MAX_SINGLE_CHARS = 80  # a name, a code, a number
MAX_ANSWER_CHARS = 2000  # any answer that isn't a list
# A list can be long and right: "which rules apply" can be 400+ IDs (about 2,000 characters).
# v1-v3: the 2,000 cap refused right 414-ID answers, and the agent "fixed" them by changing its
# method until the list was short enough (1465, 1472, 1493). This cap only catches runaway text.
MAX_LIST_CHARS = 20_000

NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")
PERCENT_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?%?$")
COUNTRY_CODE = re.compile(r"^[A-Z]{2}$")
LETTER = re.compile(r"^[A-Z]$")
# One letter written as a one-item list: questions say "provide the response in a list even if
# there is only one value" while their guidelines say "just one letter"; the scorer accepts both.
LETTER_IN_LIST = re.compile(r"""^\[\s*['"]?[A-Z]['"]?\s*\]$""")
OPTION = re.compile(r"^[A-Z]\. \S.*$")
NAME_FEE = re.compile(r"^([^:\s][^:]*?):\s?(-?\d+(?:\.\d+)?)$")
GROUP_ITEM = re.compile(r"^([^:]+?):\s?(-?\d+(?:\.\d+)?)$")
# A number as printed by Python or pandas: 12, -0.5, 1,234.5, 1.2e-05.
EVIDENCE_NUMBER = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
DECIMALS = re.compile(r"rounded to (\d+) decimal", re.IGNORECASE)


@dataclass(frozen=True)
class Rule:
    """The answer shape a guideline asks for."""

    kind: str  # number | list | name_fee | grouped | letter | option | yes_no | name | country_code
    decimals: int | None = None  # "rounded to N decimals"
    percent: bool = False  # a percentage: a trailing % is allowed
    empty_ok: bool = False  # "If the answer is an empty list, reply with an empty string"
    item: str | None = None  # list items' own shape: "country_code"; for name_fee, "aci"
    text: str = ""  # the guideline it came from

    def describe(self) -> str:
        names = {"number": "a number", "list": "a comma-separated list (A, B, C)",
                 "name_fee": "name:number", "grouped": "[group: amount, ...] sorted by amount",
                 "letter": "one capital letter", "option": "'X. description'", "yes_no": "yes or no",
                 "name": "a single name", "country_code": "a two-letter country code"}
        text = names[self.kind]
        if self.decimals is not None:
            text += f", at most {self.decimals} decimals"
        if self.percent:
            text += " (a percentage)"
        return text


def rule_for(guidelines: str | None) -> Rule | None:
    """The shape the guidelines ask for, or None when no rule covers them."""
    if not guidelines:
        return None
    g = " ".join(guidelines.split())
    low = g.lower()
    found = DECIMALS.search(g)
    decimals = int(found.group(1)) if found else None
    if "[grouping_i: amount_i" in low:
        return Rule("grouped", decimals=decimals, text=g)
    if "{card_scheme}:{fee}" in low:
        # "the selected ACI ... in this format: {card_scheme}:{fee}": the part before the colon
        # is an ACI letter, whatever the placeholder is called (v1 answered "NexPay:0.20").
        return Rule("name_fee", decimals=decimals, item="aci" if "selected aci" in low else None, text=g)
    if "in the form 'x. y'" in low:
        return Rule("option", text=g)
    if "just one letter" in low:
        return Rule("letter", text=g)
    if re.search(r"\beither yes or no\b", low):
        return Rule("yes_no", text=g)
    if re.search(r"comma (separated|delimited) list", low):
        return Rule("list", empty_ok="empty list" in low and "empty string" in low,
                    item="country_code" if "list of country codes" in low else None, text=g)
    if re.search(r"\b(just )?(a|the) country code\b", low):
        return Rule("country_code", text=g)
    if re.search(r"just a number|be a number|the exact number|just a number of|number representing", low):
        return Rule("number", decimals=decimals, percent="percentage" in low, text=g)
    if re.search(r"just the name of|column's name|just the string representing", low):
        return Rule("name", text=g)
    return None


# ---------------------------------------------------------------- format

def decimals_of(number: str) -> int:
    number = number.rstrip("%")
    return len(number.split(".", 1)[1]) if "." in number else 0


def split_list(answer: str) -> list[str]:
    return [item.strip() for item in answer.split(",")]


def check_format(answer: str, rule: Rule | None) -> list[str]:
    """What is wrong with the answer's shape; [] when it fits (or no rule applies)."""
    if answer == NOT_APPLICABLE:
        return []
    if answer.strip().lower() in {"not applicable", "n/a", "not applicable."}:
        return [f"write exactly '{NOT_APPLICABLE}' when there is no applicable answer"]
    problems: list[str] = []
    if "\n" in answer:
        problems.append("the answer must be on one line")
    limit = MAX_LIST_CHARS if rule is not None and rule.kind == "list" else MAX_ANSWER_CHARS
    if len(answer) > limit:
        problems.append(f"the answer is {len(answer):,} characters, longer than any answer of this "
                        f"shape; give just the value, without explanation")
    if rule is None:
        return problems

    def too_precise(number: str, what: str = "the number") -> None:
        if rule.decimals is not None and decimals_of(number) > rule.decimals:
            problems.append(f"{what} {number} has {decimals_of(number)} decimals; round to {rule.decimals}")

    kind = rule.kind
    if kind == "number":
        pattern = PERCENT_NUMBER if rule.percent else NUMBER
        if not pattern.match(answer):
            problems.append(f"expected just a number{' (a % sign is allowed)' if rule.percent else ''}, "
                            f"with no units, currency signs, thousands separators or words; got {answer!r}")
        else:
            too_precise(answer)
    elif kind == "list":
        if answer == "":
            if not rule.empty_ok:
                problems.append("an empty answer isn't allowed here; give the list or 'Not Applicable'")
        elif answer.startswith("[") or answer.endswith("]"):
            problems.append("write the list without brackets: A, B, C")
        else:
            items = split_list(answer)
            if any(item == "" for item in items):
                problems.append("the list has an empty item (a doubled or trailing comma)")
            if rule.item == "country_code":
                bad = [item for item in items if item and not COUNTRY_CODE.match(item)]
                if bad:
                    problems.append(f"items must be two-letter country codes; not: {', '.join(bad[:5])}")
    elif kind == "name_fee":
        match = NAME_FEE.match(answer)
        if not match:
            example = "E:0.12" if rule.item == "aci" else "GlobalCard:0.12"
            problems.append(f"expected name:number, e.g. {example}; got {answer!r}")
        else:
            if rule.item == "aci" and not LETTER.match(match.group(1).strip()):
                problems.append(f"the part before ':' must be the selected ACI's letter (e.g. E), "
                                f"not {match.group(1).strip()!r}")
            too_precise(match.group(2), "the fee")
    elif kind == "grouped":
        if not (answer.startswith("[") and answer.endswith("]")):
            problems.append("expected a bracketed list: [group_a: 1.23, group_b: 4.56]")
        else:
            inner = answer[1:-1].strip()
            items = [item.strip() for item in inner.split(",")] if inner else []
            amounts = []
            for item in items:
                match = GROUP_ITEM.match(item)
                if not match:
                    problems.append(f"each item must be 'group: amount'; not {item!r}")
                    continue
                too_precise(match.group(2), f"the amount for {match.group(1)}")
                amounts.append(float(match.group(2)))
            if amounts != sorted(amounts):
                problems.append("the items must be sorted by amount, smallest first")
    elif kind == "letter":
        if not (LETTER.match(answer) or LETTER_IN_LIST.match(answer)):
            problems.append(f"expected one capital letter, e.g. B; got {answer!r}")
    elif kind == "option":
        if not OPTION.match(answer):
            problems.append(f"expected 'X. description', e.g. 'B. BE'; got {answer!r}")
    elif kind == "yes_no":
        if answer.lower() not in ("yes", "no"):
            problems.append(f"expected yes or no; got {answer!r}")
    elif kind == "country_code":
        if not COUNTRY_CODE.match(answer):
            problems.append(f"expected a two-letter country code, e.g. NL; got {answer!r}")
    elif kind == "name":
        if not answer:
            problems.append("the answer is empty; give the name or 'Not Applicable'")
        elif len(answer) > MAX_SINGLE_CHARS or answer.endswith(".") or "," in answer:
            problems.append(f"expected just the name, not a sentence or a list; got {answer!r}")
    return problems


# ---------------------------------------------------------------- evidence

def evidence_numbers(evidence: str) -> list[float]:
    numbers = []
    for text in EVIDENCE_NUMBER.findall(evidence):
        try:
            numbers.append(float(text.replace(",", "")))
        except ValueError:
            continue
    return numbers


def number_shown(value: str, numbers: list[float], percent: bool = False) -> bool:
    """Some printed number rounds to ``value`` at its own precision (for a percentage, also
    a printed fraction times 100)."""
    target = float(value.rstrip("%"))
    places = decimals_of(value)
    tolerance = 0.5 * 10 ** -places + 1e-9 * max(1.0, abs(target))
    scales = (1.0, 100.0) if percent or value.endswith("%") else (1.0,)
    return any(math.isfinite(n) and abs(n * scale - target) <= tolerance
               for n in numbers for scale in scales)


def text_shown(value: str, evidence: str) -> bool:
    """``value`` appears as a whole token (so "NL" isn't found inside "online")."""
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", evidence,
                     re.IGNORECASE) is not None


def missing_evidence(answer: str, rule: Rule | None, evidence: str) -> list[str]:
    """Parts of the answer that no tool output shows. Choices (yes/no, a letter, an option)
    and 'Not Applicable' are judgements, not values, so they aren't looked up."""
    if answer in (NOT_APPLICABLE, "") or (rule and rule.kind in ("letter", "option", "yes_no")):
        return []
    numbers = evidence_numbers(evidence)
    missing: list[str] = []

    def need_number(value: str) -> None:
        if not number_shown(value, numbers, percent=bool(rule and rule.percent)):
            missing.append(value)

    def need_text(value: str) -> None:
        if value and not text_shown(value, evidence):
            missing.append(value)

    kind = rule.kind if rule else None
    if kind == "name_fee" and (match := NAME_FEE.match(answer)):
        need_text(match.group(1).strip())
        need_number(match.group(2))
    elif kind == "grouped" and answer.startswith("[") and answer.endswith("]"):
        for item in (i.strip() for i in answer[1:-1].split(",") if i.strip()):
            if match := GROUP_ITEM.match(item):
                need_text(match.group(1).strip())
                need_number(match.group(2))
    elif kind == "list":
        for item in split_list(answer):
            (need_number if NUMBER.match(item) else need_text)(item)
    elif PERCENT_NUMBER.match(answer):
        need_number(answer)
    else:
        need_text(answer)
    return missing
