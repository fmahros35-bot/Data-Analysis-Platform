"""The logic behind the Data Explorer section: the filter conditions, how they
combine, and the rows the column inspector shows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from eda import mode_label_from_series, top_answer
from shared import (
    ColumnKind, InvalidOperationError, UnsupportedColumnError, clean_text, to_datetime,
    to_numeric
)

from shared import Part


# --- Filter conditions -----------------------------------------------------

NO_VALUE = "none"
NUMBER = "number"
TEXT = "text"
DATE = "date"
CHOICE = "choice"
NUMBER_RANGE = "number_range"
DATE_RANGE = "date_range"


@dataclass(frozen=True)
class Operator:

    key: str
    label: str
    kinds: frozenset[ColumnKind]
    value_kind: str


_ORDERED = frozenset({ColumnKind.NUMERIC, ColumnKind.DATETIME})
_TEXTUAL = frozenset({ColumnKind.CATEGORICAL, ColumnKind.TEXT, ColumnKind.BOOLEAN})
_ANY = frozenset(ColumnKind)

OPERATORS: tuple[Operator, ...] = (
    Operator("equals", "equals", _ANY, CHOICE),
    Operator("not_equals", "does not equal", _ANY, CHOICE),
    Operator("contains", "contains", _TEXTUAL, TEXT),
    Operator("starts_with", "starts with", _TEXTUAL, TEXT),
    Operator("greater", "is greater than", _ORDERED, NUMBER),
    Operator("greater_equal", "is at least", _ORDERED, NUMBER),
    Operator("less", "is less than", _ORDERED, NUMBER),
    Operator("less_equal", "is at most", _ORDERED, NUMBER),
    Operator("between", "is between", _ORDERED, NUMBER_RANGE),
    Operator("is_missing", "is missing", _ANY, NO_VALUE),
    Operator("is_not_missing", "is not missing", _ANY, NO_VALUE),
)

_BY_KEY = {operator.key: operator for operator in OPERATORS}

_DATE_VALUE_OVERRIDES = {
    "greater": DATE,
    "greater_equal": DATE,
    "less": DATE,
    "less_equal": DATE,
    "between": DATE_RANGE,
}


@dataclass
class Condition:

    column: str
    operator: str
    value: Any = None
    value_to: Any = None

    def describe(self):
        operator = _BY_KEY.get(self.operator)
        label = operator.label if operator else self.operator
        if operator is not None and operator.value_kind == NO_VALUE:
            return f"{self.column} {label}"
        if operator is not None and operator.value_kind in (NUMBER_RANGE, DATE_RANGE):
            return f"{self.column} {label} {self.value} and {self.value_to}"
        return f"{self.column} {label} {self.value}"


def operators_for(kind):
    return [operator for operator in OPERATORS if kind in operator.kinds]


def value_kind(operator_key, kind):
    operator = _BY_KEY[operator_key]
    if kind is ColumnKind.DATETIME and operator_key in _DATE_VALUE_OVERRIDES:
        return _DATE_VALUE_OVERRIDES[operator_key]
    if kind is ColumnKind.DATETIME and operator.value_kind == CHOICE:
        return DATE
    if kind is ColumnKind.NUMERIC and operator.value_kind == CHOICE:
        return NUMBER
    return operator.value_kind


def _values(frame, column):
    return frame[column]


def integer_like(frame, column):
    values = to_numeric(_values(frame, column)).dropna()
    if values.empty:
        return False
    return bool((values % 1 == 0).all())


def _condition_mask(frame, condition, profile):
    series = _values(frame, condition.column)
    operator = condition.operator

    if operator == "is_missing":
        return series.isna()
    if operator == "is_not_missing":
        return series.notna()

    if operator in ("contains", "starts_with"):
        text = clean_text(series).fillna("").astype(str)
        needle = str(condition.value)
        if operator == "contains":
            return text.str.contains(needle, case=False, regex=False)
        return text.str.lower().str.startswith(needle.lower())

    if operator in ("equals", "not_equals"):
        if profile.kind in _ORDERED:
            if profile.kind is ColumnKind.NUMERIC:
                left = to_numeric(series)
                right = to_numeric(pd.Series([condition.value])).iloc[0]
            else:
                left = to_datetime(series)
                right = to_datetime(pd.Series([condition.value])).iloc[0]
        else:
            left = clean_text(series).astype("string")
            right = str(condition.value)
        equal = (left == right).fillna(False).astype(bool)
        if operator == "not_equals":
            return series.notna() & ~equal
        return equal

    values = to_numeric(series) if profile.kind is ColumnKind.NUMERIC else to_datetime(series)
    if operator == "greater":
        return (values > condition.value).fillna(False)
    if operator == "greater_equal":
        return (values >= condition.value).fillna(False)
    if operator == "less":
        return (values < condition.value).fillna(False)
    if operator == "less_equal":
        return (values <= condition.value).fillna(False)
    if operator == "between":
        low, high = sorted([condition.value, condition.value_to])
        return values.between(low, high).fillna(False)
    raise InvalidOperationError(f"'{operator}' is not a known filter operator.")


def check_condition(profile, condition):
    operator = _BY_KEY.get(condition.operator)
    if operator is None:
        raise InvalidOperationError(f"'{condition.operator}' is not a known filter operator.")
    if profile.kind not in operator.kinds:
        raise UnsupportedColumnError(
            column=condition.column,
            kind=profile.kind.label,
            operation=f"filter with '{operator.label}'",
            reason=f"'{operator.label}' needs a {', '.join(kind.label.lower() for kind in operator.kinds)} column.",
            hint="Pick one of the operators offered for this column.",
        )
    if operator.value_kind != NO_VALUE and condition.value is None:
        raise InvalidOperationError(f"Give a value for '{operator.label}' on {condition.column}.")
    return operator


def combined_mask(
    frame,
    profile_by_name,
    conditions,
    match_all= True,
):
    if not conditions:
        return pd.Series(True, index=frame.index)
    masks = []
    for condition in conditions:
        profile = profile_by_name.get(condition.column)
        if profile is None:
            raise InvalidOperationError(f"Unknown column: {condition.column}.")
        check_condition(profile, condition)
        masks.append(_condition_mask(frame, condition, profile).reindex(frame.index).fillna(False))

    result = masks[0]
    for mask in masks[1:]:
        result = result & mask if match_all else result | mask
    return result


def describe(conditions, match_all= True):
    if not conditions:
        return "no conditions"
    joiner = " AND " if match_all else " OR "
    return joiner.join(condition.describe() for condition in conditions)

CHOICE_LIMIT = 300



def stat_rows(column, series, frame):
    if column.numeric is not None:
        stats = column.numeric
        pairs = [
            ("Count (non-missing)", f"{stats.count:,}"),
            ("Mean", f"{stats.mean:,.2f}"),
            ("Median", f"{stats.median:,.2f}"),
            ("Mode", mode_label_from_series(series)),
            ("Standard deviation", f"{stats.std:,.2f}"),
            ("Minimum", f"{stats.minimum:,.2f}"),
            ("First quartile (Q1)", f"{stats.q1:,.2f}"),
            ("Third quartile (Q3)", f"{stats.q3:,.2f}"),
            ("Maximum", f"{stats.maximum:,.2f}"),
            (
                "Outliers by IQR",
                f"{stats.outlier_count:,} "
                f"(fence {stats.lower_bound:,.2f} to {stats.upper_bound:,.2f})",
            ),
        ]
        return pd.DataFrame(pairs, columns=["Statistic", "Value"])
    if column.top_values:
        value, count, share = top_answer(column, frame)
        what = "answer" if column.flags.is_multiselect else "value"
        return pd.DataFrame(
            [
                (
                    "Distinct values",
                    f"{column.distinct_label} · most frequent {what} {value} "
                    f"({count:,} rows, {share:.1f}%)",
                )
            ],
            columns=["Statistic", "Value"],
        )
    return pd.DataFrame(columns=["Statistic", "Value"])


def quality_rows(column):
    flags = column.flags
    non_numeric = f"{flags.non_numeric_count:,}"
    if flags.non_numeric_examples:
        non_numeric += " — e.g. " + ", ".join(flags.non_numeric_examples[:3])
    rows = [
        ("Missing values", f"{column.missing:,} ({column.missing_pct:.1f}%)", "Empty cells"),
        ("Distinct values", column.distinct_label, "Values that appear at least once, as the file has them"),
        ("Placeholder tokens", f"{flags.placeholder_count:,}", "Cells saying unknown / N/A / none"),
        ("Extra spaces", f"{flags.padding_count:,}", "Values with leading or trailing spaces"),
        ("Case variants", f"{flags.case_variant_count:,}", "Same value written with different case"),
        ("Non-numeric values", non_numeric, "Cells that would not survive a numeric cast"),
        ("Numeric stored as text", "yes" if flags.stored_as_text else "no", "Numbers saved as strings"),
        ("Identifier", "yes" if flags.is_likely_id else "no", "A record key, not a measurement"),
        ("Multi-select", "yes" if flags.is_multiselect else "no", "Several answers in one cell"),
    ]
    return pd.DataFrame(rows, columns=["Check", "Result", "What it means"])


def choice_options(frame, column):
    values = frame[column].dropna().astype(str).str.strip()
    return [str(value) for value in values.value_counts().head(CHOICE_LIMIT).index]


def default_number(column):
    stats = column.numeric
    return float(stats.median) if stats is not None else 0.0


filters = Part(__name__)
