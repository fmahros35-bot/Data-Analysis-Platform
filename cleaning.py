"""The logic behind the Data Cleaning section: missing values, duplicate rows,
type conversion, text hygiene and outliers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from pandas.api import types as ptypes

from shared import (
    ChangeSummary, ColumnKind, FALSE_TOKENS, InvalidOperationError, MISSING, NothingToDo,
    OUTLIER_IQR_FACTOR, PLACEHOLDER_TOKENS, TRUE_TOKENS, UnsupportedColumnError, clean_text,
    name_tokens, number_text, sample, sample as sample_values, to_numeric
)

from shared import Part


# What the effect panel prints in its "After" column for a value that no longer
# exists. A step that deletes rows or a column has no after sample of its own, so
# it says what happened to each sampled value instead of leaving the list empty.
DELETED_ROW = "(row deleted)"
DELETED_COLUMN = "(column deleted)"


# --- Type conversion -------------------------------------------------------

TARGETS: dict[ColumnKind, tuple[ColumnKind, ...]] = {
    ColumnKind.NUMERIC: (ColumnKind.CATEGORICAL, ColumnKind.TEXT),
    ColumnKind.CATEGORICAL: (ColumnKind.NUMERIC, ColumnKind.DATETIME, ColumnKind.TEXT),
    ColumnKind.TEXT: (ColumnKind.NUMERIC, ColumnKind.DATETIME, ColumnKind.CATEGORICAL),
    ColumnKind.BOOLEAN: (ColumnKind.NUMERIC, ColumnKind.CATEGORICAL, ColumnKind.TEXT),
    ColumnKind.DATETIME: (ColumnKind.CATEGORICAL, ColumnKind.TEXT),
    ColumnKind.EMPTY: (),
}

REFUSALS: dict[tuple[ColumnKind, ColumnKind], str] = {
    (ColumnKind.NUMERIC, ColumnKind.DATETIME): (
        "A number does not say when. If the values are years or an epoch, add a real date column instead."
    ),
    (ColumnKind.DATETIME, ColumnKind.NUMERIC): (
        "Turning a date into a number gives nanoseconds since 1970, which is never what is meant. "
        "Extract the year, month or day instead."
    ),
    (ColumnKind.EMPTY, ColumnKind.NUMERIC): "This column has no values at all.",
}


@dataclass(frozen=True)


class CastPreview:

    column: str
    source: ColumnKind
    target: ColumnKind
    convertible: int
    unconvertible: int
    examples: list[str]
    before_sample: list[str]
    after_sample: list[str]

    @property
    def loses_data(self):
        return self.unconvertible > 0


def stored_kind(dtype):
    name = str(dtype)
    if name.startswith("category"):
        return ColumnKind.CATEGORICAL
    if name.startswith("bool"):
        return ColumnKind.BOOLEAN
    if name.startswith("datetime"):
        return ColumnKind.DATETIME
    if name == "object" or name.startswith("string"):
        return ColumnKind.TEXT
    return ColumnKind.NUMERIC


def targets_for(kind, dtype=None):
    targets = list(TARGETS.get(kind, ()))
    if dtype is None or kind is ColumnKind.EMPTY or kind in targets:
        return targets
    if stored_kind(dtype) is not kind:
        targets.insert(0, kind)
    return targets


def refusal_reason(source, target):
    if source is target:
        return "The column is already this type."
    specific = REFUSALS.get((source, target))
    if specific:
        return specific
    return (
        f"Converting {source.label.lower()} to {target.label.lower()} is not offered here; "
        "it would either lose information or produce values that mean nothing."
    )


def _convert(series, source, target, boolean_to_numbers=False):
    if target is ColumnKind.NUMERIC:
        if source is ColumnKind.BOOLEAN:
            if not boolean_to_numbers:
                raise NothingToDo(
                    "Mapping true/false to 1/0 is a choice: tick the box to allow it."
                )
            lowered = clean_text(series).str.lower()
            return lowered.map(lambda value: 1.0 if value in TRUE_TOKENS else (0.0 if value in FALSE_TOKENS else None))
        return to_numeric(series)
    if target is ColumnKind.DATETIME:
        return pd.to_datetime(clean_text(series), errors="coerce", format="mixed")
    if target is ColumnKind.BOOLEAN:
        lowered = clean_text(series).str.lower()
        mapped = lowered.map(
            lambda value: True if value in TRUE_TOKENS else (False if value in FALSE_TOKENS else None)
        )
        return mapped.astype("boolean")
    if target is ColumnKind.CATEGORICAL:
        return series.astype("category")
    if target is ColumnKind.TEXT:
        return series.astype("string")
    raise InvalidOperationError(f"Converting to {target.label} is not supported.")


def cast_preview(
    frame,
    column,
    source,
    target,
    boolean_to_numbers=False,
):
    if target not in targets_for(source, frame[column].dtype):
        raise UnsupportedColumnError(
            column=column,
            kind=source.label,
            operation=f"convert to {target.label.lower()}",
            reason=refusal_reason(source, target),
            hint="Pick one of the conversions offered for this column.",
        )

    series = frame[column]
    converted = _convert(series, source, target, boolean_to_numbers)
    if target in (ColumnKind.CATEGORICAL, ColumnKind.TEXT):
        convertible, unconvertible = int(series.notna().sum()), 0
    else:
        convertible = int(converted.notna().sum())
        unconvertible = int(series.notna().sum()) - convertible

    failed = series.notna() & converted.isna() if unconvertible else pd.Series(False, index=series.index)
    return CastPreview(
        column=column,
        source=source,
        target=target,
        convertible=convertible,
        unconvertible=unconvertible,
        examples=sample(series[failed], 5),
        before_sample=sample(series, 5),
        after_sample=sample(converted, 5),
    )


def cast(
    frame,
    column,
    source,
    target,
    confirm_loss=False,
    boolean_to_numbers=False,
):
    result = cast_preview(frame, column, source, target, boolean_to_numbers)
    if result.loses_data and not confirm_loss:
        raise InvalidOperationError(
            f"{result.unconvertible:,} values in '{column}' are not readable as {target.label.lower()} "
            f"(for example: {', '.join(result.examples[:3])}). "
            "Nothing was changed. Tick the confirmation box to convert anyway and let those values become missing."
        )

    new_frame = frame.copy()
    new_frame[column] = _convert(frame[column], source, target, boolean_to_numbers)
    detail = f"{result.convertible:,} values converted to {target.label.lower()}"
    if result.unconvertible:
        detail += f"; {result.unconvertible:,} became missing"
    return new_frame, ChangeSummary(
        title=f"Converted '{column}' to {target.label.lower()}",
        detail=detail + ".",
        column=column,
        cells_changed=result.convertible,
        before_sample=result.before_sample,
        after_sample=result.after_sample,
    )

# --- Duplicate rows --------------------------------------------------------

KEEP_FIRST = "first"
KEEP_LAST = "last"
KEEP_CHOICES = (KEEP_FIRST, KEEP_LAST)

KEEP_LABELS = {
    KEEP_FIRST: "First occurrence",
    KEEP_LAST: "Last occurrence",
}


def checked_keep(keep):
    if keep not in KEEP_CHOICES:
        raise InvalidOperationError(
            f"'{keep}' is not a way of keeping one row of a group. Use first or last."
        )
    return keep


def duplicate_mask(frame, columns=None, keep=KEEP_FIRST):
    return frame.duplicated(subset=columns, keep=checked_keep(keep))


def duplicate_count(frame, columns=None, keep=KEEP_FIRST):
    return int(duplicate_mask(frame, columns, keep).sum())


def all_duplicate_mask(frame, columns=None):
    return frame.duplicated(subset=columns, keep=False)


def duplicate_examples(frame, columns=None, limit=10, keep=KEEP_FIRST):
    mask = all_duplicate_mask(frame, columns)
    going = duplicate_mask(frame, columns, keep).to_numpy()
    picked = going[mask.to_numpy()][:limit]
    examples = frame[mask].head(limit).copy()
    examples.insert(0, "Kept", ["no" if flag else "yes" for flag in picked])
    return examples.reset_index(drop=True)


def suggested_ignore_columns(profile):
    return [column.name for column in profile.columns if column.flags.is_likely_id]


def drop_duplicates(frame, columns=None, keep=KEEP_FIRST):
    if columns is not None and not columns:
        raise InvalidOperationError("Choose at least one column to compare, or compare whole rows.")
    unknown = [name for name in (columns or []) if name not in frame.columns]
    if unknown:
        raise InvalidOperationError(f"Unknown column(s): {', '.join(unknown)}.")

    removed = duplicate_count(frame, columns, keep)
    if removed == 0:
        raise InvalidOperationError("There are no duplicate rows to remove with this choice of columns.")

    new_frame = frame.drop_duplicates(subset=columns, keep=checked_keep(keep))
    scope = "whole rows" if columns is None else f"every column except {', '.join(columns)}"
    kept = "first" if keep == KEEP_FIRST else "last"
    return new_frame, ChangeSummary(
        title=f"Removed {removed:,} duplicate rows",
        detail=(
            f"Compared on {scope}. The {kept} copy of each group was kept. "
            f"Rows kept: {len(new_frame):,} of {len(frame):,}."
        ),
        rows_affected=removed,
    )

# --- Missing values --------------------------------------------------------

@dataclass(frozen=True)


class Strategy:

    key: str
    label: str
    allowed: frozenset[ColumnKind]
    explanation: str


_ANY_BUT_EMPTY = frozenset(
    {ColumnKind.NUMERIC, ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN, ColumnKind.DATETIME, ColumnKind.TEXT}
)
_ALL_KINDS = frozenset(ColumnKind)

STRATEGIES: dict[str, Strategy] = {
    "mean": Strategy(
        "mean", "Mean (average)", frozenset({ColumnKind.NUMERIC}),
        "The average of the column. Only exists for numbers.",
    ),
    "median": Strategy(
        "median", "Median (middle value)", frozenset({ColumnKind.NUMERIC}),
        "The middle value: safer than the mean when the column has outliers.",
    ),
    "mode": Strategy(
        "mode", "Most frequent value", frozenset({ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN, ColumnKind.NUMERIC, ColumnKind.DATETIME}),
        "The value that appears most often. Refused for free text, where there is no meaningful 'most common'.",
    ),
    "constant": Strategy(
        "constant", "A fixed value", _ANY_BUT_EMPTY,
        "Fill every gap with a value you type, such as 'Unknown' or 0.",
    ),
    "drop_rows": Strategy(
        "drop_rows", "Delete the rows", _ALL_KINDS,
        "Remove every row where this column is empty.",
    ),
    "drop_column": Strategy(
        "drop_column", "Delete the column", _ALL_KINDS,
        "Remove the column entirely.",
    ),
}


def available_strategies(kind):
    return [strategy for strategy in STRATEGIES.values() if kind in strategy.allowed]


def validate_strategy(kind, key, column):
    strategy = STRATEGIES.get(key)
    if strategy is None:
        raise InvalidOperationError(f"'{key}' is not a known way of handling missing values.")
    if kind not in strategy.allowed:
        alternatives = ", ".join(item.label for item in available_strategies(kind)) or "none"
        reason = (
            f"A {strategy.label.lower()} does not exist for a {kind.label.lower()} column."
            if key in ("mean", "median")
            else f"{strategy.label} does not apply to a {kind.label.lower()} column."
        )
        raise UnsupportedColumnError(
            column=column, kind=kind.label, operation=f"fill missing values with '{strategy.label}'",
            reason=reason, hint=f"What does apply here: {alternatives}.",
        )
    return strategy


def fill_value(frame, column, strategy, kind, constant=None):
    series = frame[column]
    if strategy == "mean":
        return float(to_numeric(series).mean())
    if strategy == "median":
        return float(to_numeric(series).median())
    if strategy == "mode":
        counts = clean_text(series).dropna().value_counts()
        if counts.empty:
            raise InvalidOperationError(f"'{column}' has no values to take the most frequent one from.")
        return _value_for_kind(counts.index[0], column, kind)
    if strategy == "constant":
        return _validate_constant(constant, column, kind)
    raise InvalidOperationError(f"'{strategy}' does not need a fill value.")


def _fill_series(series, value):
    if not ptypes.is_integer_dtype(series.dtype):
        return series.fillna(value)
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number) or float(number).is_integer():
        return series.fillna(value)
    return series.astype("Float64").fillna(value)


def _value_for_kind(value, column, kind):
    if kind is ColumnKind.NUMERIC:
        number = pd.to_numeric(value, errors="coerce")
        if pd.isna(number):
            raise UnsupportedColumnError(
                column=column, kind=kind.label, operation="fill with the most frequent value",
                reason=f"'{value}' is not a number.", hint="Fill with the median instead, or convert the column to text.",
            )
        return int(number) if float(number).is_integer() else float(number)
    if kind is ColumnKind.DATETIME:
        moment = pd.to_datetime(value, errors="coerce")
        if pd.isna(moment):
            raise UnsupportedColumnError(
                column=column, kind=kind.label, operation="fill with the most frequent value",
                reason=f"'{value}' is not a date.", hint="Fill with a date you type instead.",
            )
        return moment
    if kind is ColumnKind.BOOLEAN:
        lowered = str(value).strip().lower()
        if lowered in TRUE_TOKENS:
            return True
        if lowered in FALSE_TOKENS:
            return False
    return value


def _validate_constant(constant, column, kind):
    if constant is None or str(constant).strip() == "":
        raise InvalidOperationError("Type the value to fill with.")
    text = str(constant).strip()
    if kind is ColumnKind.NUMERIC:
        number = pd.to_numeric(text, errors="coerce")
        if pd.isna(number):
            raise UnsupportedColumnError(
                column=column, kind=kind.label, operation="fill with a constant",
                reason=f"'{text}' is not a number.", hint="Use a numeric value, or fill with the median instead.",
            )
        return float(number)
    if kind is ColumnKind.DATETIME:
        moment = pd.to_datetime(text, errors="coerce")
        if pd.isna(moment):
            raise UnsupportedColumnError(
                column=column, kind=kind.label, operation="fill with a constant",
                reason=f"'{text}' is not a date.", hint="Use a date such as 2024-01-31.",
            )
        return moment
    if kind is ColumnKind.BOOLEAN:
        lowered = text.lower()
        if lowered not in {"true", "false", "yes", "no", "1", "0"}:
            raise UnsupportedColumnError(
                column=column, kind=kind.label, operation="fill with a constant",
                reason=f"'{text}' is not a true/false value.", hint="Use true/false or yes/no.",
            )
        return lowered in {"true", "yes", "1"}
    return text


@dataclass(frozen=True)


class MissingPreview:

    column: str
    cells: int
    rows_removed: int
    fill: str
    before_sample: list[str]
    after_sample: list[str]


def missing_preview(
    frame, column, kind, strategy, constant=None
):
    validate_strategy(kind, strategy, column)
    series = frame[column]
    missing = int(series.isna().sum())
    if missing == 0:
        raise InvalidOperationError(f"'{column}' has no missing values to fill.")

    gaps = series.isna()
    if strategy == "drop_rows":
        return MissingPreview(column, 0, missing, "", _missing_samples(series[gaps]), [])
    if strategy == "drop_column":
        return MissingPreview(column, 0, 0, "", _missing_samples(series[gaps]), [])

    value = fill_value(frame, column, strategy, kind, constant)
    filled = _fill_series(series, value)
    return MissingPreview(
        column=column,
        cells=missing,
        rows_removed=0,
        fill=str(value),
        before_sample=_missing_samples(series[gaps]),
        after_sample=_missing_samples(filled[gaps]),
    )


def apply(
    frame, column, kind, strategy, constant=None
):
    result = missing_preview(frame, column, kind, strategy, constant)
    new_frame = frame.copy()

    if strategy == "drop_column":
        new_frame = new_frame.drop(columns=[column])
        return new_frame, ChangeSummary(
            title=f"Deleted column '{column}'",
            detail=f"Removed {column} and its {int(frame[column].isna().sum()):,} missing values.",
            rows_affected=0, column=column,
            before_sample=result.before_sample,
            after_sample=[DELETED_COLUMN] * len(result.before_sample),
        )

    if strategy == "drop_rows":
        new_frame = new_frame.dropna(subset=[column])
        return new_frame, ChangeSummary(
            title=f"Deleted {result.rows_removed:,} rows with no '{column}'",
            detail=f"Rows kept: {len(new_frame):,} of {len(frame):,}.",
            rows_affected=result.rows_removed, column=column,
            before_sample=result.before_sample,
            after_sample=[DELETED_ROW] * len(result.before_sample),
        )

    value = fill_value(frame, column, strategy, kind, constant)
    new_frame[column] = _fill_series(new_frame[column], value)
    label = STRATEGIES[strategy].label.lower()
    return new_frame, ChangeSummary(
        title=f"Filled {result.cells:,} missing value{'' if result.cells == 1 else 's'} in '{column}'",
        detail=f"Strategy: {label}, value {value!r}.",
        cells_changed=result.cells, column=column,
        before_sample=result.before_sample, after_sample=result.after_sample,
    )


def fill_all(
    frame,
    profile,
    numeric_strategy="median",
    categorical_strategy="mode",
    constant="Unknown",
):
    new_frame = frame.copy()
    filled_columns, cells, skipped = 0, 0, []

    for column in profile.columns:
        if column.missing == 0 or column.kind is ColumnKind.EMPTY:
            continue
        if column.kind is ColumnKind.NUMERIC:
            strategy = numeric_strategy
        elif column.kind in (ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN, ColumnKind.DATETIME):
            strategy = categorical_strategy
        else:
            skipped.append(f"{column.name} ({column.kind.label})")
            continue
        if column.kind not in STRATEGIES[strategy].allowed:
            skipped.append(f"{column.name} ({column.kind.label})")
            continue
        new_frame, summary = apply(
            new_frame, column.name, column.kind, strategy,
            constant if strategy == "constant" else None,
        )
        filled_columns += 1
        cells += summary.cells_changed

    detail = f"{filled_columns} columns filled, {cells:,} cells in total."
    if skipped:
        detail += " Left alone because the strategy does not apply: " + ", ".join(skipped[:6]) + "."
    return new_frame, ChangeSummary(
        title=f"Filled missing values in {filled_columns} columns",
        detail=detail, cells_changed=cells,
    )


def _missing_samples(series, limit=5):
    return sample_values(series, limit)

# --- Outliers --------------------------------------------------------------

NO_RULE = "none"
NON_NEGATIVE = "non_negative"
BOUNDED = "bounded"

RULE_LABELS = {
    NO_RULE: "No rule",
    NON_NEGATIVE: "Cannot be negative",
    BOUNDED: "Between two bounds",
}

NON_NEGATIVE_TOKENS = frozenset(
    {
        "count", "number", "num", "quantity", "qty", "amount", "total", "sum",
        "age", "year", "years", "yrs", "month", "months", "day", "days", "week",
        "weeks", "hour", "hours", "minute", "minutes", "duration", "experience",
        "exp", "tenure", "distance", "weight", "height", "size", "length",
        "price", "salary", "income", "wage", "cost", "revenue", "percent",
        "percentage", "rank", "visits", "clicks", "views", "people", "employees",
    }
)

BOUNDED_TOKENS = frozenset(
    {"score", "rating", "grade", "level", "stars", "satisfaction", "likert", "scale", "trust", "sentiment"}
)

MAX_SCALE_SPAN = 20
MAX_SCALE_VALUES = 40
SCALE_COVERAGE = 0.9

# Measure families: a value cannot be true beyond its family's ceiling, whatever
# the file. The column's own words say which family it belongs to; the ceiling is
# a fact about the world, not about the dataset.
AGE_TOKENS = frozenset({"age", "ages"})
YEARS_TOKENS = frozenset(
    {"year", "years", "yr", "yrs", "experience", "exp", "tenure", "month", "months"}
)
MONEY_TOKENS = frozenset(
    {
        "pay", "salary", "salaries", "income", "wage", "wages", "earnings", "cost", "costs",
        "price", "revenue", "comp", "compensation", "fee", "fees", "spend", "budget",
    }
)

MAX_AGE = 120.0
MAX_YEARS = 70.0
MAX_MONEY = 100_000_000.0


@dataclass(frozen=True)


class Rule:

    kind: str = NO_RULE
    low: float | None = None
    high: float | None = None

    def is_set(self):
        return self.kind != NO_RULE

    def describe(self):
        if self.kind == NON_NEGATIVE:
            return "cannot be negative"
        if self.kind == BOUNDED:
            if self.low is not None and self.high is not None:
                return f"between {number_text(self.low)} and {number_text(self.high)}"
            if self.low is not None:
                return f"at least {number_text(self.low)}"
            if self.high is not None:
                return f"at most {number_text(self.high)}"
        return "no rule"


@dataclass(frozen=True)


class OutlierInfo:

    column: str
    lower: float
    upper: float
    count: int
    share: float
    minimum: float
    maximum: float
    tested: int = 0

    @property
    def collapsed(self):
        return self.lower >= self.upper


@dataclass(frozen=True)


class InvalidInfo:

    column: str
    rule: Rule
    count: int
    share: float
    table: pd.DataFrame


def _require_numeric(column, kind, is_identifier):
    if kind is not ColumnKind.NUMERIC:
        raise UnsupportedColumnError(
            column=column, kind=kind.label, operation="look for outliers",
            reason="The IQR rule needs numbers to compute quartiles from.",
            hint="Outliers only apply to numeric columns.",
        )
    if is_identifier:
        raise UnsupportedColumnError(
            column=column, kind=kind.label, operation="look for outliers",
            reason="This column is a record key: its values are labels, not measurements.",
            hint="Identifiers are excluded from all statistics.",
        )


def _flags(comparison):
    return comparison.fillna(False).astype(bool)


def _violations(numbers, rule):
    blank = pd.Series(False, index=numbers.index)
    if rule is None or rule.kind == NO_RULE:
        return blank
    if rule.kind == NON_NEGATIVE:
        return _flags(numbers < 0)
    below = _flags(numbers < rule.low) if rule.low is not None else blank
    above = _flags(numbers > rule.high) if rule.high is not None else blank
    return below | above


def _outside_fences(numbers, lower, upper):
    return _flags((numbers < lower) | (numbers > upper))


def _invalid_reason(value, rule):
    if rule.kind == NON_NEGATIVE:
        return "negative value"
    if rule.low is not None and value < rule.low:
        return f"below the minimum of {number_text(rule.low)}"
    return f"above the maximum of {number_text(rule.high)}"


def _outlier_reason(value, info):
    return "below the lower fence" if value < info.lower else "above the upper fence"


def _flagged_table(frame, numbers, mask, reason_of):
    flagged = mask.to_numpy()
    values = numbers.to_numpy()
    rows = [
        {"Row": position + 1, "Value": values[position], "Reason": reason_of(values[position])}
        for position in range(len(values))
        if flagged[position]
    ]
    return pd.DataFrame(rows, columns=["Row", "Value", "Reason"])


def invalid_info(frame, column, kind, rule, is_identifier=False):
    _require_numeric(column, kind, is_identifier)
    numbers = to_numeric(frame[column])
    total = int(numbers.notna().sum())
    if total == 0:
        raise InvalidOperationError(f"'{column}' has no numbers to check.")
    rule = rule if rule is not None else Rule()
    bad = _violations(numbers, rule)
    count = int(bad.sum())
    return InvalidInfo(
        column=column,
        rule=rule,
        count=count,
        share=count / total * 100,
        table=_flagged_table(frame, numbers, bad, lambda value: _invalid_reason(value, rule)),
    )


def outlier_info(frame, column, kind, is_identifier=False, rule=None):
    _require_numeric(column, kind, is_identifier)
    numbers = to_numeric(frame[column])
    valid = numbers[~_violations(numbers, rule)]
    values = valid.dropna()
    if values.empty:
        raise InvalidOperationError(
            f"'{column}' has no values left once the rule is applied, so there is nothing to test."
        )
    q1, q3 = float(values.quantile(0.25)), float(values.quantile(0.75))
    spread = q3 - q1
    lower = q1 - OUTLIER_IQR_FACTOR * spread
    upper = q3 + OUTLIER_IQR_FACTOR * spread
    outside = _outside_fences(valid, lower, upper) if spread > 0 else pd.Series(False, index=valid.index)
    count = int(outside.sum())
    return OutlierInfo(
        column=column,
        lower=lower,
        upper=upper,
        count=count,
        share=count / values.size * 100,
        minimum=float(values.min()),
        maximum=float(values.max()),
        tested=int(values.size),
    )


def outlier_values(frame, column, kind, is_identifier=False, rule=None):
    info = outlier_info(frame, column, kind, is_identifier, rule)
    numbers = to_numeric(frame[column])
    if info.collapsed:
        return _flagged_table(
            frame, numbers, pd.Series(False, index=numbers.index), lambda value: _outlier_reason(value, info)
        )
    valid = ~_violations(numbers, rule)
    outside = valid & _outside_fences(numbers, info.lower, info.upper)
    return _flagged_table(frame, numbers, outside, lambda value: _outlier_reason(value, info))


def outlier_table(frame, profile):
    rows = []
    for column in profile.numeric_columns:
        if column.flags.is_likely_id:
            continue
        info = outlier_info(frame, column.name, column.kind)
        rows.append(
            {
                "Column": column.name,
                "Lower fence": round(info.lower, 2),
                "Upper fence": round(info.upper, 2),
                "Outliers": info.count,
                "Share %": round(info.share, 2),
                "Minimum": info.minimum,
                "Maximum": info.maximum,
            }
        )
    return pd.DataFrame(rows)


def _whole_numbers(numbers):
    if numbers.empty or (numbers % 1 != 0).any():
        return None
    return sorted({int(value) for value in numbers.unique()})


def _longest_run(values):
    best = (values[0], values[0])
    current = best
    for value in values[1:]:
        current = (current[0], value) if value == current[1] + 1 else (value, value)
        if current[1] - current[0] > best[1] - best[0]:
            best = current
    return best


def _suggest_negative(numbers, tokens):
    if not tokens & NON_NEGATIVE_TOKENS:
        return None
    if float(numbers.min()) >= 0:
        return None
    return Rule(NON_NEGATIVE)


def _suggest_scale(numbers, tokens):
    whole = _whole_numbers(numbers)
    if whole is None or not 2 <= len(whole) <= MAX_SCALE_VALUES:
        return None
    low, high = _longest_run(whole)
    if high - low > MAX_SCALE_SPAN:
        return None
    inside = float(numbers.between(low, high).mean())
    if inside < SCALE_COVERAGE or inside >= 1:
        return None
    if not (tokens & BOUNDED_TOKENS or low <= 1):
        return None
    return Rule(BOUNDED, float(low), float(high))


def _suggest_family_range(numbers, tokens):
    """A plausible range for a measure family, from the values and the column's words.

    Age cannot pass 120, nobody has worked for 70 years, and a yearly pay of
    888,888,888 is a sentinel rather than a salary. The range is only suggested
    when it would catch something, and the user still chooses it.
    """
    if tokens & AGE_TOKENS:
        low, high = 0.0, MAX_AGE
    elif tokens & YEARS_TOKENS:
        low, high = 0.0, MAX_YEARS
    elif tokens & MONEY_TOKENS:
        low, high = 0.0, MAX_MONEY
    else:
        return None
    above = int((numbers > high).sum())
    below = int((numbers < low).sum())
    if not above and not below:
        return None
    if below and not above:
        return Rule(NON_NEGATIVE)
    return Rule(BOUNDED, low, high)


def suggest_rule(column, series):
    if column.kind is not ColumnKind.NUMERIC or column.flags.is_likely_id:
        return None
    numbers = to_numeric(series).dropna()
    if numbers.empty:
        return None
    tokens = set(name_tokens(column.name))
    return (
        _suggest_scale(numbers, tokens)
        or _suggest_family_range(numbers, tokens)
        or _suggest_negative(numbers, tokens)
    )


def _column_profile(profile, column):
    if not profile.has_column(column):
        raise InvalidOperationError(f"Unknown column: {column}.")
    return profile.column(column)


def _outlier_samples(table, limit=5):
    return [number_text(value) for value in table["Value"].head(limit)]


def replace_invalid(frame, profile, column, rule):
    column_profile = _column_profile(profile, column)
    info = invalid_info(frame, column, column_profile.kind, rule, column_profile.flags.is_likely_id)
    if info.count == 0:
        raise InvalidOperationError(f"'{column}' has no values that break the rule.")

    new_frame = frame.copy()
    original = new_frame[column]
    numbers = to_numeric(original)
    bad = _violations(numbers, rule)
    replaced = numbers.astype("float64").mask(bad)
    # Only a value that is a number can break a numeric rule, so a word sitting in
    # the column (such as 'unknown') is left as it is. It cannot travel through the
    # numeric mask: masking a value back into a number column would try to read it
    # as a number and fail, so the column is rebuilt as objects when words are there.
    words = original.notna() & numbers.isna()
    if words.any():
        new_frame[column] = replaced.where(numbers.notna(), original.astype(object).where(words))
    else:
        new_frame[column] = replaced
    before = _outlier_samples(info.table)
    return new_frame, ChangeSummary(
        title=f"Replaced {info.count:,} invalid values in '{column}' with missing",
        detail=f"Rule: {rule.describe()}. The cells are empty now, ready for a fill.",
        cells_changed=info.count, column=column,
        before_sample=before, after_sample=[MISSING] * len(before),
    )


def remove_invalid_rows(frame, profile, column, rule):
    column_profile = _column_profile(profile, column)
    info = invalid_info(frame, column, column_profile.kind, rule, column_profile.flags.is_likely_id)
    if info.count == 0:
        raise InvalidOperationError(f"'{column}' has no values that break the rule.")

    new_frame = frame[~_violations(to_numeric(frame[column]), rule)]
    removed = len(frame) - len(new_frame)
    before = _outlier_samples(info.table)
    return new_frame, ChangeSummary(
        title=f"Removed {removed:,} rows with invalid '{column}' values",
        detail=f"Rule: {rule.describe()}. Rows kept: {len(new_frame):,} of {len(frame):,}.",
        rows_affected=removed, column=column,
        before_sample=before, after_sample=[DELETED_ROW] * len(before),
    )


def cap_outliers(frame, profile, column, rule=None):
    column_profile = _column_profile(profile, column)
    info = outlier_info(frame, column, column_profile.kind, column_profile.flags.is_likely_id, rule)
    if info.count == 0:
        raise InvalidOperationError(f"'{column}' has no outliers by the IQR rule.")

    new_frame = frame.copy()
    numbers = to_numeric(new_frame[column]).astype("float64")
    kept_text = int((numbers.isna() & new_frame[column].notna()).sum())
    outside = ~_violations(numbers, rule) & _outside_fences(numbers, info.lower, info.upper)
    clipped = numbers.clip(lower=info.lower, upper=info.upper)
    new_frame[column] = numbers.mask(outside, clipped).where(numbers.notna(), new_frame[column])
    detail = f"Values pulled inside {info.lower:,.2f} … {info.upper:,.2f}."
    if kept_text:
        detail += f" {kept_text:,} value(s) that are not numbers were left as they were."
    return new_frame, ChangeSummary(
        title=f"Capped {info.count:,} outliers in '{column}'",
        detail=detail,
        column=column, cells_changed=info.count,
    )


def remove_outliers(frame, profile, column, rule=None):
    column_profile = _column_profile(profile, column)
    info = outlier_info(frame, column, column_profile.kind, column_profile.flags.is_likely_id, rule)
    if info.count == 0:
        raise InvalidOperationError(f"'{column}' has no outliers by the IQR rule.")

    numbers = to_numeric(frame[column])
    outside = ~_violations(numbers, rule) & _outside_fences(numbers, info.lower, info.upper)
    new_frame = frame[~outside]
    return new_frame, ChangeSummary(
        title=f"Removed {len(frame) - len(new_frame):,} rows with outliers in '{column}'",
        detail=f"Kept values between {info.lower:,.2f} and {info.upper:,.2f}. Rows kept: {len(new_frame):,} of {len(frame):,}.",
        rows_affected=len(frame) - len(new_frame), column=column,
    )

# --- Text hygiene ----------------------------------------------------------

CASE_MODES = {"lower": "lower case", "upper": "UPPER CASE", "title": "Title Case"}


def require_text(column, kind):
    if kind in (ColumnKind.NUMERIC, ColumnKind.DATETIME, ColumnKind.EMPTY):
        raise UnsupportedColumnError(
            column=column, kind=kind.label, operation="clean its text",
            reason="There is no text in this column to clean.",
            hint="Text operations apply to categorical and free-text columns.",
        )


def count_padding(frame, column):
    series = frame[column].dropna().astype("string")
    return int(((series != series.str.strip()) & (series.str.len() > 0)).sum())


def count_case_changes(frame, column, mode):
    series = frame[column].dropna().astype("string")
    converted = {"lower": series.str.lower(), "upper": series.str.upper(), "title": series.str.title()}[mode]
    return int((series != converted).sum())


def count_placeholders(frame, column, tokens):
    lowered = clean_text(frame[column]).dropna().astype(str).str.lower()
    return int(lowered.isin([token.lower() for token in tokens]).sum())


def placeholder_tokens_present(frame, column):
    lowered = clean_text(frame[column]).dropna().astype(str).str.lower()
    found = set(lowered.unique()) & set(PLACEHOLDER_TOKENS)
    return sorted(token for token in found if token)


def text_issue_table(frame, profile):
    rows = []
    for column in profile.columns:
        if column.kind in (ColumnKind.NUMERIC, ColumnKind.DATETIME, ColumnKind.EMPTY):
            continue
        padding = count_padding(frame, column.name)
        placeholders = count_placeholders(frame, column.name, list(PLACEHOLDER_TOKENS))
        if padding or placeholders or column.flags.has_case_variants:
            rows.append(
                {
                    "Column": column.name,
                    "Type": column.kind.label,
                    "Padded cells": padding,
                    "Placeholder cells": placeholders,
                    "Case variants": column.flags.case_variant_count,
                }
            )
    return pd.DataFrame(rows)


def _check_columns(frame, columns):
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise InvalidOperationError(f"Unknown column(s): {', '.join(missing)}.")
    if not columns:
        raise InvalidOperationError("Choose at least one column.")


def trim_whitespace(frame, columns):
    _check_columns(frame, columns)
    new_frame = frame.copy()
    changed = 0
    for name in columns:
        before = frame[name].astype("string")
        after = clean_text(frame[name])
        changed += int((before.fillna("<na>") != after.fillna("<na>")).sum())
        new_frame[name] = after
    if changed == 0:
        raise InvalidOperationError("No cell in these columns has extra spaces.")
    return new_frame, ChangeSummary(
        title=f"Trimmed spaces in {changed:,} cell{'' if changed == 1 else 's'}",
        detail=f"Columns: {', '.join(columns[:6])}" + (" and more" if len(columns) > 6 else "") + ".",
        cells_changed=changed,
    )


def change_case(frame, columns, mode):
    _check_columns(frame, columns)
    if mode not in CASE_MODES:
        raise InvalidOperationError(f"'{mode}' is not a case option.")
    new_frame = frame.copy()
    changed = 0
    for name in columns:
        before = frame[name].astype("string")
        after = {"lower": before.str.lower(), "upper": before.str.upper(), "title": before.str.title()}[mode]
        changed += int(((before != after) & before.notna()).sum())
        new_frame[name] = after
    if changed == 0:
        raise InvalidOperationError(f"No value in these columns needs converting to {CASE_MODES[mode]}.")
    return new_frame, ChangeSummary(
        title=f"Converted {changed:,} cells to {CASE_MODES[mode]}",
        detail=f"Columns: {', '.join(columns[:6])}" + (" and more" if len(columns) > 6 else "") + ".",
        cells_changed=changed,
    )


def placeholders_to_missing(
    frame, columns, tokens
):
    _check_columns(frame, columns)
    if not tokens:
        raise InvalidOperationError("Choose at least one placeholder word.")
    wanted = {token.lower() for token in tokens}
    new_frame = frame.copy()
    changed = 0
    for name in columns:
        series = frame[name].astype("string")
        hit = series.str.strip().str.lower().isin(wanted)
        changed += int(hit.sum())
        new_frame[name] = series.mask(hit, pd.NA)
    if changed == 0:
        raise InvalidOperationError("None of these columns contains the chosen placeholder words.")
    return new_frame, ChangeSummary(
        title=f"Turned {changed:,} placeholder cell{'' if changed == 1 else 's'} into missing",
        detail=f"Words treated as missing: {', '.join(sorted(wanted)[:8])}.",
        cells_changed=changed,
    )


casting = Part(__name__, {'preview': 'cast_preview'})


duplicates = Part(__name__)


missing = Part(__name__, {'_samples': '_missing_samples', 'preview': 'missing_preview'})


outliers = Part(__name__, {'_samples': '_outlier_samples'})


text = Part(__name__)
