"""The logic behind the Exploratory Data Analysis section: summary tables,
frequencies, group by, correlation and two-column relationships."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from shared import (
    ColumnKind, DEFAULT_TOP_N, InvalidOperationError, NothingToDo, UnsupportedColumnError,
    clean_text, number_text, to_numeric
)

from shared import Part


# --- Correlation -----------------------------------------------------------

METHODS = {"pearson": "Pearson (linear)", "spearman": "Spearman (rank)"}

MIN_POINTS = 5


def measurable_columns(profile):
    return [column.name for column in profile.numeric_columns if not column.flags.is_likely_id]


def correlation_matrix(frame, columns, method="pearson"):
    if method not in METHODS:
        raise InvalidOperationError(f"'{method}' is not a correlation method.")
    if len(columns) < 2:
        raise InvalidOperationError("Choose at least two numeric columns.")
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise InvalidOperationError(f"Unknown column(s): {', '.join(missing)}.")

    numeric = frame[columns].apply(to_numeric)
    numeric = numeric.loc[:, numeric.notna().sum() >= MIN_POINTS]
    if numeric.shape[1] < 2:
        raise InvalidOperationError(
            f"Fewer than two of these columns hold at least {MIN_POINTS} numbers, so no coefficient "
            "can be trusted. Choose columns with more data."
        )
    return numeric.corr(method=method, min_periods=MIN_POINTS).round(3)


def pair_counts(frame, columns):
    numeric = frame[columns].apply(to_numeric)
    return {
        (first, second): int(numeric[[first, second]].dropna().shape[0])
        for index, first in enumerate(columns)
        for second in columns[index + 1 :]
    }


def strongest_pairs(matrix, limit=10, counts=None):
    pairs = []
    columns = list(matrix.columns)
    for first in range(len(columns)):
        for second in range(first + 1, len(columns)):
            value = matrix.iloc[first, second]
            if pd.isna(value):
                continue
            pairs.append(
                {
                    "First column": columns[first],
                    "Second column": columns[second],
                    "Correlation": round(float(value), 3),
                    "Rows": (counts or {}).get((columns[first], columns[second]), 0),
                    "_strength": abs(float(value)),
                }
            )
    table = pd.DataFrame(pairs)
    if table.empty:
        return table
    table = table.sort_values("_strength", ascending=False).drop(columns="_strength")
    return table.head(limit).reset_index(drop=True)


def describe_strength(value):
    magnitude = abs(value)
    direction = "positive" if value >= 0 else "negative"
    if magnitude < 0.1:
        return "no real relationship"
    if magnitude < 0.3:
        return f"a weak {direction} relationship"
    if magnitude < 0.5:
        return f"a moderate {direction} relationship"
    if magnitude < 0.7:
        return f"a strong {direction} relationship"
    return f"a very strong {direction} relationship"

# --- Frequencies and distinct values ---------------------------------------

def value_frequency(series, limit=DEFAULT_TOP_N, include_missing=False):
    values = series if include_missing else series.dropna()
    counts = values.value_counts(dropna=not include_missing).head(limit)
    total = int(values.notna().sum()) if not include_missing else len(values)
    if total == 0 or counts.empty:
        return pd.DataFrame(columns=["Value", "Count", "%", "Cumulative %"])
    percentages = counts / total * 100
    return pd.DataFrame(
        {
            "Value": [str(value) for value in counts.index],
            "Count": counts.to_numpy(),
            "%": percentages.round(2).to_numpy(),
            "Cumulative %": percentages.cumsum().round(2).to_numpy(),
        }
    )


@dataclass(frozen=True)


class ValueList:

    table: pd.DataFrame
    total: int
    empty: int

    @property
    def matched(self):
        return len(self.table)

    @property
    def is_empty(self):
        return self.table.empty


def _value_order(labels):
    numbers = to_numeric(labels)
    if numbers.notna().all():
        return numbers.to_numpy().argsort(kind="stable")
    return labels.astype(str).str.lower().to_numpy().argsort(kind="stable")


def every_value(series, search=""):
    values = clean_text(series).dropna()
    empty = int(len(series) - len(values))
    if values.empty:
        return ValueList(pd.DataFrame(columns=["Value", "Rows"]), 0, empty)

    counts = values.value_counts()
    labels = pd.Series(counts.index.astype(str))
    rows = pd.Series(counts.to_numpy())
    order = _value_order(labels)
    labels = labels.iloc[order].reset_index(drop=True)
    rows = rows.iloc[order].reset_index(drop=True)
    total = len(labels)

    if search:
        keep = labels.str.contains(str(search), case=False, regex=False)
        labels = labels[keep].reset_index(drop=True)
        rows = rows[keep].reset_index(drop=True)

    return ValueList(pd.DataFrame({"Value": labels, "Rows": rows}), total, empty)


def distinct_values(series, limit=500):
    values = (
        clean_text(series).dropna().unique().tolist()
        if series.dtype == object
        else series.dropna().unique().tolist()
    )
    return sorted(str(value) for value in values)[:limit]


def multi_select_counts(series, delimiter=";", limit=DEFAULT_TOP_N):
    if not delimiter:
        raise InvalidOperationError("Choose the character that separates the answers.")
    answers = clean_text(series).dropna().astype(str)
    if answers.empty:
        raise InvalidOperationError("This column has no values to split.")
    if not answers.str.contains(delimiter, regex=False).any():
        candidates = [item for item in (";", "|", ",") if answers.str.contains(item, regex=False).any()]
        hint = f" This column uses '{candidates[0]}'." if candidates else " No cell holds more than one answer."
        raise NothingToDo(f"No value contains '{delimiter}', so there is nothing to split.{hint}")

    exploded = answers.str.split(delimiter).explode().str.strip().replace("", pd.NA).dropna()
    if exploded.empty:
        raise InvalidOperationError(f"No values contain '{delimiter}', so there is nothing to count.")

    counts = exploded.value_counts().head(limit)
    respondents = int(answers.size)
    return pd.DataFrame(
        {
            "Answer": counts.index.astype(str),
            "Mentions": counts.to_numpy(),
            "Share of respondents %": (counts.to_numpy() / respondents * 100).round(2),
            "Share of all answers %": (counts.to_numpy() / exploded.size * 100).round(2),
        }
    )

# --- Group by --------------------------------------------------------------

@dataclass(frozen=True)


class Aggregation:

    key: str
    label: str
    numeric_only: bool


AGGREGATIONS: tuple[Aggregation, ...] = (
    Aggregation("count", "Rows", False),
    Aggregation("nunique", "Distinct values", False),
    Aggregation("mean", "Mean", True),
    Aggregation("median", "Median", True),
    Aggregation("sum", "Sum", True),
    Aggregation("min", "Minimum", True),
    Aggregation("max", "Maximum", True),
    Aggregation("std", "Standard deviation", True),
)

_BY_KEY = {aggregation.key: aggregation for aggregation in AGGREGATIONS}


def aggregations_for(kind):
    return [
        aggregation
        for aggregation in AGGREGATIONS
        if not aggregation.numeric_only or kind is ColumnKind.NUMERIC
    ]


def validate(aggregation, kind, column):
    chosen = _BY_KEY.get(aggregation)
    if chosen is None:
        raise InvalidOperationError(f"'{aggregation}' is not a known aggregation.")
    if chosen.numeric_only and kind is not ColumnKind.NUMERIC:
        raise UnsupportedColumnError(
            column=column,
            kind=kind.label,
            operation=f"compute the {chosen.label.lower()}",
            reason=f"A {chosen.label.lower()} only exists for numbers.",
            hint="Use Rows or Distinct values for this column.",
        )
    return chosen


def summary_column(aggregation):
    """The name of the column a grouping holds its summary in."""
    chosen = _BY_KEY.get(aggregation)
    if chosen is None:
        raise InvalidOperationError(f"'{aggregation}' is not a known aggregation.")
    if chosen.key == "count":
        return "Rows"
    if chosen.key == "nunique":
        return "Distinct values"
    return chosen.label


def group_aggregate(
    frame,
    by,
    target,
    target_kind,
    aggregation,
    limit=25,
):
    if not by:
        raise InvalidOperationError("Choose at least one column to group by.")
    missing = [name for name in by + [target] if name not in frame.columns]
    if missing:
        raise InvalidOperationError(f"Unknown column(s): {', '.join(missing)}.")

    chosen = validate(aggregation, target_kind, target)
    working = frame.copy()
    if chosen.numeric_only:
        working[target] = to_numeric(working[target])

    grouped = working.groupby(by, dropna=False, observed=True)
    rows = grouped.size().rename("Rows")
    if chosen.key == "count":
        table = rows.to_frame()
    elif chosen.key == "nunique":
        table = pd.concat([grouped[target].nunique().rename("Distinct values"), rows], axis=1)
    else:
        table = pd.concat([getattr(grouped[target], chosen.key)().rename(chosen.label), rows], axis=1)

    table = table.reset_index()
    # Name the summary column outright. Its position moves with the number of
    # grouping columns, so an index into the frame picks a grouping column as soon
    # as there are two of them.
    sort_column = summary_column(chosen.key)
    table = table.sort_values(sort_column, ascending=False).head(limit).reset_index(drop=True)
    for column in table.columns:
        if table[column].dtype.kind in "fc":
            table[column] = table[column].round(3)
    return table

# --- Two columns compared --------------------------------------------------

MAX_CATEGORIES = 60


@dataclass(frozen=True)


class PairResult:

    title: str
    method: str
    summary: str
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    chart_labels: list[str] = field(default_factory=list)
    chart_values: list[float] = field(default_factory=list)
    chart_title: str = ""
    note: str = ""


def _kind(profile, name):
    if not profile.has_column(name):
        raise InvalidOperationError(f"Unknown column: {name}.")
    return profile.column(name).kind


def _is_categorical(kind):
    return kind in (ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN, ColumnKind.TEXT)


def _require_measurement(profile, name):
    column = profile.column(name)
    if column.flags.is_likely_id:
        raise UnsupportedColumnError(
            column=name, kind=column.kind.label, operation="compare it as a number",
            reason="This column is a record key: its values identify rows, they are not measurements.",
            hint="Pick a measured numeric column instead.",
        )


def _categories(series, name):
    values = clean_text(series).dropna().astype(str)
    distinct = values.nunique()
    if distinct < 2:
        raise NothingToDo(f"'{name}' has fewer than two distinct values, so there is nothing to compare.")
    if distinct > MAX_CATEGORIES:
        raise InvalidOperationError(
            f"'{name}' has {distinct:,} distinct values. Comparing categories needs a column with at most "
            f"{MAX_CATEGORIES}. Pick a column with fewer values, or inspect it on its own."
        )
    return values


def _numeric_pair(frame, x, y):
    pair = pd.DataFrame({"x": to_numeric(frame[x]), "y": to_numeric(frame[y])}).dropna()
    if len(pair) < 3:
        raise InvalidOperationError("Fewer than three complete pairs, which is not enough to correlate.")
    coefficient = float(pair["x"].corr(pair["y"]))
    strength = describe_strength(coefficient)
    table = pd.DataFrame(
        {
            "Measure": ["Rows compared", "Correlation (r)", "R squared", "Meaning"],
            "Value": [f"{len(pair):,}", f"{coefficient:.3f}", f"{coefficient ** 2:.3f}", strength],
        }
    )
    return PairResult(
        title=f"{x} against {y}",
        method="Correlation (Pearson)",
        summary=(
            f"{x} and {y} show {strength}: r = {coefficient:.3f} over {len(pair):,} rows. "
            f"r runs from -1 to +1; {coefficient ** 2:.3f} of the variation in one is explained by the other."
        ),
        table=table,
    )


def _category_and_number(frame, category, number):
    groups = _categories(frame[category], category)
    values = to_numeric(frame[number])
    combined = pd.DataFrame({"group": groups, "value": values}).dropna()
    if combined.empty:
        raise InvalidOperationError("No row has both a category and a number, so the two cannot be compared.")

    table = (
        combined.groupby("group")["value"]
        .agg(Rows="size", Mean="mean", Median="median", Std="std", Minimum="min", Maximum="max")
        .round(3)
        .reset_index()
        .sort_values("Mean", ascending=False)
    )
    highest, lowest = table.iloc[0], table.iloc[-1]
    return PairResult(
        title=f"{number} across {category}",
        method="Grouped averages",
        summary=(
            f"{number} averages {highest['Mean']:,.2f} in {highest['group']} and {lowest['Mean']:,.2f} in "
            f"{lowest['group']}, across {len(table)} groups. The table shows the median and spread as well, "
            "because an average alone can hide a lopsided group."
        ),
        table=table,
        chart_labels=[str(value) for value in table["group"]],
        chart_values=[float(value) for value in table["Mean"]],
        chart_title=f"Average {number} by {category}",
        note="Groups with no rows are absent; a group with very few rows is shown but says little.",
    )


def _two_categories(frame, x, y):
    left = _categories(frame[x], x)
    right = _categories(frame[y], y)
    combined = pd.DataFrame({"left": left, "right": right}).dropna()
    if combined.empty:
        raise InvalidOperationError("No row has both categories, so the two cannot be compared.")

    counts = pd.crosstab(combined["left"], combined["right"])
    table = counts.reset_index()
    total = int(counts.to_numpy().sum())
    biggest = counts.stack().idxmax()
    biggest_count = int(counts.stack().max())
    return PairResult(
        title=f"{x} against {y}",
        method="Crosstab",
        summary=(
            f"{total:,} rows have both answers. The most common combination is {biggest[0]} with {biggest[1]}: "
            f"{biggest_count:,} rows ({biggest_count / total * 100:.1f}%)."
        ),
        table=table,
        note="Each cell counts the rows that hold that pair of answers.",
    )


def analyse_pair(frame, profile, x, y):
    if x == y:
        raise NothingToDo("Choose two different columns.")
    kind_x, kind_y = _kind(profile, x), _kind(profile, y)

    if kind_x is ColumnKind.NUMERIC:
        _require_measurement(profile, x)
    if kind_y is ColumnKind.NUMERIC:
        _require_measurement(profile, y)

    if kind_x is ColumnKind.NUMERIC and kind_y is ColumnKind.NUMERIC:
        return _numeric_pair(frame, x, y)
    if _is_categorical(kind_x) and _is_categorical(kind_y):
        return _two_categories(frame, x, y)
    if kind_x is ColumnKind.NUMERIC and _is_categorical(kind_y):
        return _category_and_number(frame, y, x)
    if kind_y is ColumnKind.NUMERIC and _is_categorical(kind_x):
        return _category_and_number(frame, x, y)
    raise NothingToDo(
        f"{kind_x.label} against {kind_y.label} has no comparison here. "
        "Pick two numbers, two categories, or one of each."
    )

# --- Summary tables --------------------------------------------------------

def numeric_summary_table(profile, frame=None):
    rows = []
    for column in profile.numeric_columns:
        stats = column.numeric
        if stats is None or column.flags.is_likely_id:
            continue
        rows.append(
            {
                "Column": column.name,
                "Count": stats.count,
                "Mean": number_text(stats.mean),
                "Median": number_text(stats.median),
                "Mode": mode_label(frame, column.name) if frame is not None else "",
                "Std": number_text(stats.std),
                "Min": number_text(stats.minimum),
                "Q1": number_text(stats.q1),
                "Q3": number_text(stats.q3),
                "Max": number_text(stats.maximum),
                "IQR outliers": stats.outlier_count,
            }
        )
    return pd.DataFrame(rows)


def mode_label_from_series(values):
    values = to_numeric(values).dropna()
    counts = values.value_counts()
    if counts.empty:
        return ""
    top = counts.max()
    tied = counts[counts == top].index.tolist()
    if len(tied) == 1:
        return f"{tied[0]:g}"
    shown = ", ".join(f"{value:g}" for value in tied[:3])
    more = f" and {len(tied) - 3} more" if len(tied) > 3 else ""
    return f"{len(tied)} values tie: {shown}{more}"


def mode_label(frame, column):
    return mode_label_from_series(frame[column])


def mode_of(frame, column):
    values = to_numeric(frame[column])
    counts = values.dropna().value_counts()
    if counts.empty:
        return ""
    value = counts.index[0]
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def top_answer(column, frame=None):
    if column.flags.is_multiselect and frame is not None:
        from eda import multi_select_counts

        try:
            table = multi_select_counts(
                frame[column.name], column.flags.multiselect_delimiter or ";", limit=1
            )
        except Exception:
            table = None
        if table is not None and not table.empty:
            return (
                str(table.loc[0, "Answer"]),
                int(table.loc[0, "Mentions"]),
                float(table.loc[0, "Share of respondents %"]),
            )
    top_value, top_count = column.top_values[0] if column.top_values else ("", 0)
    share = (top_count / column.non_null * 100) if column.non_null else 0.0
    return top_value, top_count, share


def distorted_means(profile):
    names: list[str] = []
    for column in profile.numeric_columns:
        stats = column.numeric
        if stats is None or column.flags.is_likely_id:
            continue
        if stats.q3 and stats.maximum and stats.maximum > 10 * abs(stats.q3):
            names.append(column.name)
    return names


def mean_warning(profile):
    names = distorted_means(profile)
    if not names:
        return None
    joined = ", ".join(names)
    return f"{joined}: the mean is pulled up by extreme values; read the median instead."


def categorical_summary_table(profile, frame=None):
    rows = []
    for column in profile.by_kind(ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN, ColumnKind.TEXT):
        top_value, top_count, share = top_answer(column, frame)
        rows.append(
            {
                "Column": column.name,
                "Kind": column.kind.label,
                "Distinct": column.distinct_label,
                "Missing %": round(column.missing_pct, 1),
                "Most frequent": top_value,
                "Count": top_count,
                "Share %": round(share, 1),
            }
        )
    return pd.DataFrame(rows)


def missing_table(profile):
    rows = [
        {
            "Column": column.name,
            "Kind": column.kind.label,
            "Missing": column.missing,
            "Missing %": round(column.missing_pct, 2),
            "Placeholders": column.flags.placeholder_count,
        }
        for column in profile.columns
    ]
    table = pd.DataFrame(rows)
    return table.sort_values("Missing %", ascending=False).reset_index(drop=True)


def dtype_table(profile):
    rows = []
    for column in profile.columns:
        flags = []
        if column.flags.stored_as_text:
            flags.append("numeric stored as text")
        if column.flags.is_likely_id:
            flags.append("identifier")
        if column.flags.is_multiselect:
            flags.append(f"multi-select ('{column.flags.multiselect_delimiter}')")
        if column.flags.is_constant:
            flags.append("constant")
        if column.flags.placeholder_count:
            flags.append(f"{column.flags.placeholder_count} placeholders")
        if column.flags.has_padding:
            flags.append(f"{column.flags.padding_count} padded")
        if column.flags.has_case_variants:
            flags.append("mixed case")
        rows.append(
            {
                "Column": column.name,
                "Stored as": column.dtype,
                "Detected": column.kind.label,
                "Non-null": column.non_null,
                "Missing %": round(column.missing_pct, 1),
                "Distinct": column.distinct_label,
                "Notes": ", ".join(flags),
            }
        )
    return pd.DataFrame(rows)


correlation = Part(__name__)


frequency = Part(__name__)


groupby = Part(__name__)


relationships = Part(__name__)
