"""The logic behind the Visualization section: the seven chart types and the
Plotly figures they draw."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go

from eda import correlation_matrix
from shared import (
    ColumnKind, ColumnProfile, ExportError, InvalidOperationError, NothingToDo, to_numeric
)

from shared import Part


# --- The Plotly figures ----------------------------------------------------

_LAYOUT = dict(
    template="plotly_white",
    height=380,
    margin=dict(l=10, r=10, t=50, b=10),
    font=dict(size=13),
)


def _finish(figure, title, x_title= "", y_title= ""):
    figure.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, **_LAYOUT)
    return figure


def histogram(profile, series, bins= 30):
    if profile.kind is not ColumnKind.NUMERIC:
        raise ValueError(
            f"'{profile.name}' is {profile.kind.label}, not numeric: a histogram needs numbers."
        )
    figure = go.Figure(go.Histogram(x=series, nbinsx=bins, marker_color="#2f6f8f"))
    return _finish(figure, f"Distribution of {profile.name}", profile.name, "Rows")


def category_bar(profile, series, top_n= 15):
    counts = series.dropna().astype(str).value_counts().head(top_n)
    figure = go.Figure(
        go.Bar(
            x=counts.to_numpy(),
            y=[str(value) for value in counts.index],
            orientation="h",
            marker_color="#2f6f8f",
        )
    )
    figure.update_layout(yaxis=dict(autorange="reversed"))
    return _finish(figure, f"Most common values in {profile.name}", "Rows", profile.name)


def auto_chart(profile, series):
    if profile.kind is ColumnKind.NUMERIC and profile.numeric is not None:
        return histogram(profile, series)
    if profile.kind in (ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN) and profile.top_values:
        return category_bar(profile, series)
    return None


def figure_to_png(figure, width= 900, height= 460):
    try:
        return figure.to_image(format="png", width=width, height=height, scale=2)
    except Exception as error:
        raise ExportError(
            "This chart could not be rendered as an image. "
            "Install the optional package with: pip install kaleido"
        ) from error


def figure_to_html(figure):
    return figure.to_html(include_plotlyjs=True, full_html=True).encode("utf-8")


def value_bar(
    labels,
    values,
    title,
    x_title= "",
    y_title= "",
):
    figure = go.Figure(
        go.Bar(x=values, y=labels, orientation="h", marker_color="#2f6f8f")
    )
    figure.update_layout(yaxis=dict(autorange="reversed"))
    return _finish(figure, title, x_title, y_title)


def heatmap(matrix, title):
    figure = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(),
            x=list(matrix.columns),
            y=list(matrix.index),
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=[[f"{value:.2f}" for value in row] for row in matrix.to_numpy()],
            texttemplate="%{text}",
            colorbar=dict(title="r"),
        )
    )
    figure.update_layout(height=max(360, 60 + 40 * len(matrix.columns)))
    figure.update_yaxes(autorange="reversed")
    return _finish(figure, title)


PALETTE = [
    "#2f6f8f", "#4f9db8", "#8a6d3b", "#6b4f8a", "#2e7d32",
    "#b5651d", "#8c4a4a", "#3f6f9f", "#7a8b3f", "#5c5c5c",
]


def pie_counts(labels, values, title):
    figure = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.35,
            textinfo="label+percent",
            marker=dict(colors=[PALETTE[index % len(PALETTE)] for index in range(len(labels))]),
        )
    )
    return _finish(figure, title)


def box_by_group(groups, value_name, title):
    figure = go.Figure()
    for index, (label, values) in enumerate(groups):
        figure.add_trace(
            go.Box(
                y=values,
                name=str(label),
                marker_color=PALETTE[index % len(PALETTE)],
                boxpoints="outliers",
            )
        )
    figure.update_layout(showlegend=False)
    return _finish(figure, title, "", value_name)


def scatter_points(x, y, x_name, y_name, title):
    figure = go.Figure(
        go.Scattergl(
            x=x,
            y=y,
            mode="markers",
            marker=dict(size=6, color="#2f6f8f", opacity=0.55),
        )
    )
    return _finish(figure, title, x_name, y_name)


def line_series(x, y, x_name, y_name, title):
    figure = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            line=dict(color="#2f6f8f", width=2),
            marker=dict(size=4),
        )
    )
    return _finish(figure, title, x_name, y_name)

# --- The chart types and their columns -------------------------------------

MAX_PIE_VALUES = 30
DEFAULT_PIE_SLICES = 6
MAX_BOX_GROUPS = 12
MAX_POINTS = 5000

NUMERIC = (ColumnKind.NUMERIC,)
CATEGORY = (ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN)
LABEL = (ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN, ColumnKind.TEXT)
ORDERED = (ColumnKind.NUMERIC, ColumnKind.DATETIME)


@dataclass(frozen=True)
class Slot:

    key: str
    label: str
    kinds: tuple[ColumnKind, ...]
    required: bool = True
    many: bool = False
    help: str = ""


@dataclass(frozen=True)
class ChartType:

    key: str
    label: str
    needs: str
    slots: tuple[Slot, ...]


CHART_TYPES: tuple[ChartType, ...] = (
    ChartType(
        "histogram",
        "Histogram",
        "One numeric column. Shows how its values are spread.",
        (Slot("value", "Numeric column", NUMERIC),),
    ),
    ChartType(
        "bar",
        "Bar chart",
        "One category column. Shows the most common values and how many rows each one holds.",
        (Slot("category", "Category column", LABEL),),
    ),
    ChartType(
        "pie",
        "Pie chart",
        f"One category column with at most {MAX_PIE_VALUES} distinct values. Shows each value's share.",
        (Slot("category", "Category column", CATEGORY),),
    ),
    ChartType(
        "box",
        "Box plot",
        "One numeric column, and optionally a category to split it into groups.",
        (
            Slot("value", "Numeric column", NUMERIC),
            Slot("group", "Split by (optional)", CATEGORY, required=False),
        ),
    ),
    ChartType(
        "scatter",
        "Scatter plot",
        "Two numeric columns. Shows whether one moves with the other.",
        (
            Slot("x", "X axis", NUMERIC),
            Slot("y", "Y axis", NUMERIC),
        ),
    ),
    ChartType(
        "line",
        "Line chart",
        "A numeric column on Y and a number or date on X. Shows a trend in order.",
        (
            Slot("y", "Y axis", NUMERIC),
            Slot("x", "X axis", ORDERED),
        ),
    ),
    ChartType(
        "heatmap",
        "Correlation heatmap",
        "Two or more numeric columns. Shows how strongly each pair moves together.",
        (Slot("columns", "Numeric columns", NUMERIC, many=True),),
    ),
)

BY_KEY = {chart.key: chart for chart in CHART_TYPES}


def offered(profile, slot):
    usable: list[ColumnProfile] = []
    for column in profile.columns:
        if column.kind not in slot.kinds or column.non_null == 0:
            continue
        if ColumnKind.NUMERIC in slot.kinds and column.flags.is_likely_id:
            continue
        usable.append(column)
    return usable


def slot_reason(slot, profile):
    wanted = " or ".join(kind.label.lower() for kind in slot.kinds)
    present = {column.kind for column in profile.columns}
    if not present.intersection(slot.kinds):
        return f"This dataset has no {wanted} column, so this chart cannot be drawn from it."
    return f"Every {wanted} column in this dataset is either empty or an identifier, so there is nothing to plot."


def check(chart, profile, chosen):
    for slot in chart.slots:
        if slot.many:
            names = list(chosen.get(slot.key) or [])
            if len(names) < 2:
                raise InvalidOperationError(
                    f"A {chart.label.lower()} needs at least two {slot.label.lower()}; pick one more."
                )
            for name in names:
                _check_kind(chart, slot, profile, name)
            continue

        name = chosen.get(slot.key)
        if not name:
            if slot.required:
                raise InvalidOperationError(
                    f"A {chart.label.lower()} needs a {slot.label.lower()}. Choose one, or pick another chart type."
                )
            continue
        _check_kind(chart, slot, profile, str(name))

    if chart.key in ("scatter", "line") and chosen.get("x") == chosen.get("y"):
        raise InvalidOperationError(
            f"'{chosen.get('x')}' is on both axes. Pick two different columns to compare them."
        )


def _check_kind(chart, slot, profile, name):
    if not profile.has_column(name):
        raise InvalidOperationError(
            f"'{name}' is no longer in the dataset, so this chart cannot be drawn. Pick a column again."
        )
    column = profile.column(name)
    if column.kind not in slot.kinds:
        wanted = " or ".join(kind.label.lower() for kind in slot.kinds)
        raise InvalidOperationError(
            f"'{name}' is {column.kind.label.lower()}, and a {chart.label.lower()} needs a {wanted} "
            f"column for {slot.label.lower()}."
        )
    if ColumnKind.NUMERIC in slot.kinds and column.flags.is_likely_id:
        raise InvalidOperationError(
            f"'{name}' is an identifier: a different value on almost every row, so plotting it says "
            "nothing. Pick a measured column instead."
        )


def build(
    chart,
    frame,
    profile,
    chosen,
    options= None,
):
    options = options or {}
    check(chart, profile, chosen)
    builder = {
        "histogram": _histogram,
        "bar": _bar,
        "pie": _pie,
        "box": _box,
        "scatter": _scatter,
        "line": _line,
        "heatmap": _heatmap,
    }[chart.key]
    return builder(frame, profile, chosen, options)


def _numbers(frame, name):
    return to_numeric(frame[name])


def _histogram(frame, profile, chosen, options):
    name = str(chosen["value"])
    values = _numbers(frame, name).dropna()
    if len(values) < 2:
        raise NothingToDo(f"'{name}' has fewer than two numbers to plot.")
    bins = int(options.get("bins", 30))
    figure = charts.histogram(profile.column(name), values, bins=bins)
    return figure, (
        f"{len(values):,} values of {name}, drawn in {bins} bins, "
        f"from {values.min():,.4g} to {values.max():,.4g}."
    )


def _bar(frame, profile, chosen, options):
    name = str(chosen["category"])
    top_n = int(options.get("top_n", 15))
    counts = frame[name].dropna().astype(str).value_counts()
    shown = counts.head(top_n)
    if shown.empty:
        raise InvalidOperationError(f"'{name}' has no values to count.")
    figure = charts.value_bar(
        [str(value) for value in shown.index],
        [float(value) for value in shown.values],
        f"Most common values in {name}",
        "Rows",
        name,
    )
    scope = (
        f"All {len(counts):,} distinct values."
        if len(counts) <= top_n
        else f"The {top_n} most common of {len(counts):,} distinct values."
    )
    return figure, f"{scope} {int(shown.sum()):,} rows in total."


def _pie(frame, profile, chosen, options):
    name = str(chosen["category"])
    counts = frame[name].dropna().astype(str).value_counts()
    if counts.empty:
        raise InvalidOperationError(f"'{name}' has no values to count.")
    if len(counts) > MAX_PIE_VALUES:
        raise InvalidOperationError(
            f"'{name}' has {len(counts):,} distinct values. A pie chart stays readable with a handful of "
            f"slices, so use a bar chart for this column."
        )
    slices = int(options.get("slices", DEFAULT_PIE_SLICES))
    total = int(counts.sum())
    if len(counts) > slices:
        head = counts.head(slices - 1)
        rest = counts.iloc[slices - 1 :]
        labels = [str(value) for value in head.index] + [f"Other ({len(rest)} values)"]
        values = [float(value) for value in head.values] + [float(rest.sum())]
        note = (
            f"The {len(head)} largest values, with the other {len(rest)} grouped as Other. "
            f"{total:,} rows in total."
        )
    else:
        labels = [str(value) for value in counts.index]
        values = [float(value) for value in counts.values]
        note = (
            f"{len(counts)} slices covering {total:,} rows; the largest is {counts.index[0]} "
            f"at {counts.iloc[0] / total * 100:.1f}%."
        )
    figure = charts.pie_counts(labels, values, f"Share of rows by {name}")
    return figure, note


def _box(frame, profile, chosen, options):
    name = str(chosen["value"])
    values = _numbers(frame, name)
    group = chosen.get("group")
    if not group:
        clean = values.dropna()
        if clean.empty:
            raise InvalidOperationError(f"'{name}' has no numbers to plot.")
        figure = charts.box_by_group([(name, clean.tolist())], name, f"Spread of {name}")
        return figure, f"{len(clean):,} values of {name} in one box."

    labels = frame[str(group)].astype("string").fillna("(missing)")
    order = labels.value_counts().head(MAX_BOX_GROUPS).index
    groups: list[tuple[str, list[float]]] = []
    for label in order:
        inside = values[labels == label].dropna()
        if not inside.empty:
            groups.append((str(label), inside.tolist()))
    if not groups:
        raise InvalidOperationError(f"'{name}' has no numbers in any group of '{group}'.")
    figure = charts.box_by_group(groups, name, f"{name} by {group}")
    covered = sum(len(values) for _, values in groups)
    scope = f"All {len(groups):,} groups." if len(order) < MAX_BOX_GROUPS else f"The {len(groups)} largest groups."
    return figure, f"{scope} {covered:,} values of {name} across {len(groups)} boxes."


def _scatter(frame, profile, chosen, options):
    x_name, y_name = str(chosen["x"]), str(chosen["y"])
    pair = pd.DataFrame({"x": _numbers(frame, x_name), "y": _numbers(frame, y_name)}).dropna()
    if len(pair) < 2:
        raise NothingToDo(f"'{x_name}' and '{y_name}' share fewer than two complete rows.")
    note = f"{len(pair):,} rows where both columns have a number."
    if len(pair) > MAX_POINTS:
        # The total is the rows that hold both numbers, taken before the sample
        # replaces the frame.
        total = len(pair)
        pair = pair.sample(MAX_POINTS, random_state=0).sort_values("x")
        note = f"{MAX_POINTS:,} of {total:,} points shown (a random sample, so the browser stays responsive)."
    figure = charts.scatter_points(pair["x"], pair["y"], x_name, y_name, f"{y_name} against {x_name}")
    return figure, note


def _line(frame, profile, chosen, options):
    x_name, y_name = str(chosen["x"]), str(chosen["y"])
    if profile.column(x_name).kind is ColumnKind.DATETIME:
        pair = pd.DataFrame({"x": frame[x_name], "y": _numbers(frame, y_name)}).dropna()
        pair = pair.sort_values("x")
        if len(pair) < 2:
            raise NothingToDo(f"'{x_name}' and '{y_name}' share fewer than two complete rows.")
        total = len(pair)
        note = f"{total:,} rows in order of {x_name}."
        if total > MAX_POINTS:
            step = max(1, total // MAX_POINTS)
            pair = pair.iloc[::step]
            note = f"{len(pair):,} of {total:,} rows, every {step}th in order of {x_name}, so the line stays readable."
        figure = charts.line_series(pair["x"], pair["y"], x_name, y_name, f"{y_name} in order of {x_name}")
        return figure, note

    pair = pd.DataFrame({"x": _numbers(frame, x_name), "y": _numbers(frame, y_name)}).dropna()
    if len(pair) < 2:
        raise NothingToDo(f"'{x_name}' and '{y_name}' share fewer than two complete rows.")
    averages = pair.groupby("x", as_index=False)["y"].mean().sort_values("x")
    figure = charts.line_series(
        averages["x"], averages["y"], x_name, f"Average {y_name}", f"Average {y_name} by {x_name}"
    )
    return figure, (
        f"Average of {y_name} at each of the {len(averages):,} values of {x_name}, "
        f"from {len(pair):,} rows that have both."
    )


def _heatmap(frame, profile, chosen, options):
    names = [str(name) for name in chosen["columns"]]
    matrix = correlation_matrix(frame, names)
    figure = charts.heatmap(matrix, f"Correlation between {len(matrix.columns)} columns")
    return figure, f"{len(matrix.columns)} numeric columns, {len(matrix.columns) * (len(matrix.columns) - 1) // 2} pairs."


charts = Part(__name__)


builder = Part(__name__)
