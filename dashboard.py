"""The logic behind the Dashboard section: the dataset profile, the
column-type counts, and the chart of where the data is thinnest."""

from __future__ import annotations

import plotly.graph_objects as go

from shared import (
    ColumnKind, DUPLICATE_SAMPLE_ROWS, DatasetProfile, LARGE_DATASET_ROWS, profile_column
)


# --- The dataset profile ---------------------------------------------------

def count_duplicates(frame):
    if len(frame) <= DUPLICATE_SAMPLE_ROWS:
        return int(frame.duplicated().sum()), False
    sample = frame.sample(DUPLICATE_SAMPLE_ROWS, random_state=0)
    share = sample.duplicated().mean()
    return int(round(share * len(frame))), True


def profile_dataset(frame, name="dataset"):
    columns = [profile_column(column, frame[column]) for column in frame.columns]
    rows, column_count = frame.shape
    duplicates, sampled = count_duplicates(frame)
    deep = len(frame) <= LARGE_DATASET_ROWS
    return DatasetProfile(
        name=name,
        rows=int(rows),
        columns=columns,
        memory_bytes=int(frame.memory_usage(deep=deep).sum()),
        duplicate_rows=duplicates,
        duplicates_sampled=sampled,
        total_cells=int(rows * column_count),
        missing_cells=int(frame.isna().sum().sum()),
    )


def column_kind(frame, column):
    return profile_column(column, frame[column]).kind


def columns_with_missing(profile):
    return sorted(
        (column for column in profile.columns if column.missing > 0),
        key=lambda column: column.missing_pct,
        reverse=True,
    )


def flagged_columns(profile, attribute):
    return [column for column in profile.columns if getattr(column.flags, attribute, False)]

BAR = "#2f6f63"



def type_counts(profile):
    counts = [
        ("numeric", len(profile.by_kind(ColumnKind.NUMERIC))),
        ("categorical", len(profile.by_kind(ColumnKind.CATEGORICAL)) + len(profile.by_kind(ColumnKind.BOOLEAN))),
        ("date / time", len(profile.by_kind(ColumnKind.DATETIME))),
        ("text", len(profile.by_kind(ColumnKind.TEXT))),
        ("no values here", len(profile.by_kind(ColumnKind.EMPTY))),
    ]
    return [(label, count) for label, count in counts if count]


def type_line(counts):
    return " &nbsp;·&nbsp; ".join(f"**{count}** {label}" for label, count in counts)


def missing_chart(missing, top):
    chosen = missing[:top]
    names = [column.name for column in chosen][::-1]
    shares = [round(column.missing_pct, 1) for column in chosen][::-1]
    figure = go.Figure(
        go.Bar(
            x=shares,
            y=names,
            orientation="h",
            marker_color=BAR,
            text=[f"{share:.1f}%" for share in shares],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1f}% of cells empty<extra></extra>",
        )
    )
    figure.update_layout(
        height=26 * len(chosen) + 40,
        margin=dict(l=4, r=48, t=6, b=6),
        xaxis=dict(range=[0, 108], title=None, showgrid=True, gridcolor="#ececec", ticksuffix="%"),
        yaxis=dict(title=None, tickfont=dict(size=12)),
        showlegend=False,
        bargap=0.35,
    )
    return figure
