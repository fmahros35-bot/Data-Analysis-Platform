"""Every screen in the app, and nothing else.

One render function per section, in the order the sidebar lists them. Each one
reads the working dataset, draws its widgets and calls the section module for
the numbers it shows. Streamlit appears in this file and in app.py, and nowhere
else in the project."""

from __future__ import annotations

import io
import zipfile
from contextlib import contextmanager
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import answers
import dashboard
import data_explorer
import export
import preprocessing

from cleaning import casting, duplicates, missing, outliers, text
from dashboard import columns_with_missing, profile_dataset
from data_explorer import filters, integer_like
from eda import (
    categorical_summary_table, correlation, dtype_table, frequency, groupby,
    mean_warning, numeric_summary_table, relationships, value_frequency
)
from export import (
    checks as quality_checks, frame_to_csv, frame_to_excel, frames_to_excel,
    report as report_builder
)
from preprocessing import Step, multiselect, steps
from shared import (
    ColumnKind, DAPError, ExportError, InvalidOperationError, LARGE_DATASET_ROWS,
    NothingToDo, PLACEHOLDER_TOKENS, as_text, display_frame, number_text,
    share_text, to_datetime, to_numeric
)
from visualization import auto_chart, builder, figure_to_html, figure_to_png, heatmap, value_bar

# --- Shared widgets: headings, metric rows, tables, downloads. -------------


KIND_COLOURS = {
    ColumnKind.NUMERIC: "#1f6f8b",
    ColumnKind.CATEGORICAL: "#8a6d3b",
    ColumnKind.BOOLEAN: "#6b4f8a",
    ColumnKind.DATETIME: "#2e7d32",
    ColumnKind.TEXT: "#8c4a4a",
    ColumnKind.EMPTY: "#777777",
}


def kind_badge(kind):
    colour = KIND_COLOURS.get(kind, "#555555")
    return (
        f"<span style='background:{colour};color:#fff;padding:2px 8px;"
        f"border-radius:10px;font-size:0.78rem;font-weight:600'>{kind.label}</span>"
    )


def page_intro(title, text= None):
    st.subheader(title)


def metric_row(items):
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        column.metric(label, value, help=help_text)


ROW_HEIGHT = 35
HEADER_HEIGHT = 38
TABLE_MAX_HEIGHT = 420


def show_table(
    frame,
    height= None,
    max_rows= None,
    keep_numeric_types= False,
    column_config= None,
):
    view = display_frame(frame if max_rows is None else frame.head(max_rows), keep_numeric_types)
    if height is None:
        natural = ROW_HEIGHT * len(view) + HEADER_HEIGHT
        height = min(natural, TABLE_MAX_HEIGHT)
    if column_config:
        st.dataframe(
            view, width="stretch", hide_index=True, height=height, column_config=column_config
        )
    else:
        st.dataframe(view, width="stretch", hide_index=True, height=height)


def expandable_table(
    frame,
    key,
    initial= 6,
    noun= "rows",
    show_all_label= None,
    column_config= None,
):
    if len(frame) <= initial:
        show_table(frame, column_config=column_config)
        return
    label = show_all_label or f"Show all {len(frame)} {noun}"
    show_all = st.toggle(label, key=key)
    show_table(frame if show_all else frame.head(initial), column_config=column_config)


def summary_columns():
    return {
        "Column": st.column_config.TextColumn(width="medium"),
        "Kind": st.column_config.TextColumn(width="small"),
        "Distinct": st.column_config.TextColumn(width="medium"),
        "Most frequent": st.column_config.TextColumn(width="medium"),
    }


def numeric_summary_columns():
    return {
        "Column": st.column_config.TextColumn(width=150),
        "Count": st.column_config.TextColumn(width=64),
        "Mean": st.column_config.TextColumn(width=104),
        "Median": st.column_config.TextColumn(width=96),
        "Mode": st.column_config.TextColumn(width=132),
        "Std": st.column_config.TextColumn(width=96),
        "Min": st.column_config.TextColumn(width=68),
        "Q1": st.column_config.TextColumn(width=64),
        "Q3": st.column_config.TextColumn(width=64),
        "Max": st.column_config.TextColumn(width=78),
        "IQR outliers": st.column_config.TextColumn(width=96),
    }


def quality_columns():
    return {
        "Check": st.column_config.TextColumn(width=180),
        "Result": st.column_config.TextColumn(width=300),
        "What it means": st.column_config.TextColumn(width=380),
    }


def wrapped_rows(
    rows,
    key,
    initial= 6,
    noun= "rows",
):
    total = len(rows)
    show_all = False
    if total > initial:
        show_all = st.toggle(f"Show all {total} {noun}", key=key)
    for label, tag, detail in rows if show_all else rows[:initial]:
        st.markdown(f"**{label}** &nbsp;·&nbsp; {tag}")
        st.caption(detail)


def remembered_tabs(labels, key):
    return st.tabs(labels, key=key, bind="query-params")


def keep_valid(key, options):
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]
    return key


def empty_state(message):
    st.info(message)


@contextmanager
def guarded(what):
    try:
        yield
    except NothingToDo as note:
        st.info(str(note))
    except DAPError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Something went wrong while {what}. Nothing was changed.")
        with st.expander("Technical details"):
            st.exception(error)


def download_frame(frame, label, filename, key):
    st.download_button(label, data=frame_to_csv(frame), file_name=filename, mime="text/csv", key=key)


def download_frame_excel(frame, label, filename, key):
    st.download_button(
        label,
        data=frame_to_excel(frame),
        file_name=filename,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=key,
    )

# --- The Dashboard screen. -------------------------------------------------

BAR = "#2f6f63"


def _rows_picker(state):
    choice = st.radio(
        "Rows",
        ["First", "Last", "Random"],
        horizontal=True,
        key="dashboard.rows.which",
        label_visibility="collapsed",
    )
    frame = state.current
    if choice == "Last":
        view = frame.tail(5)
    elif choice == "Random":
        view = frame.sample(min(5, len(frame)), random_state=0) if len(frame) else frame
    else:
        view = frame.head(5)
    show_table(view)


def render_dashboard(state):
    profile = state.profile()
    page_intro("Dashboard")

    if profile.rows >= LARGE_DATASET_ROWS:
        st.warning(
            f"This is a large dataset ({profile.rows:,} rows). Duplicate counting and type detection "
            "are sampled, and those numbers say so."
        )

    missing = columns_with_missing(profile)
    st.markdown("**Where the data is thinnest**")
    if missing:
        show_all = st.toggle(f"Show all {len(missing)} columns", key="dashboard.show.all")
        top = len(missing) if show_all else 12
        st.plotly_chart(dashboard.missing_chart(missing, top), width="stretch")
        if not show_all and len(missing) > 12:
            st.caption(f"Top 12 of {len(missing)} columns with gaps, worst first.")
    else:
        st.success("No missing values in this dataset.")

    metric_row(
        [
            ("Rows", f"{profile.rows:,}", "Records in the dataset"),
            ("Columns", f"{profile.column_count}", "Fields per record"),
            ("Missing cells", f"{profile.missing_pct:.1f}%", "Share of all cells that are empty"),
            (
                "Duplicate rows",
                f"{profile.duplicate_rows:,}" + ("~" if profile.duplicates_sampled else ""),
                "Rows identical in every column",
            ),
        ]
    )
    live = dashboard.type_counts(profile)
    st.caption("Columns · " + dashboard.type_line(live))
    opened = dashboard.type_counts(state.opened_profile())
    if opened != live:
        earlier = " · ".join(f"{count} {label}" for label, count in opened)
        st.caption(f"When the file was opened: {earlier}")

    with st.expander("Preview the rows"):
        _rows_picker(state)

    if state.log:
        st.markdown("**Changes made so far**")
        for entry in state.log:
            st.markdown(f"- {entry.at} — {entry.summary}")

# --- The Data Explorer screen. ---------------------------------------------

def _overview(state, profile):
    frame = state.current
    metric_row(
        [
            ("Rows", f"{frame.shape[0]:,}", None),
            ("Columns", f"{frame.shape[1]}", None),
            ("Missing cells", f"{profile.missing_pct:.1f}%", None),
        ]
    )

    st.markdown("**First rows**")
    show_table(frame.head(10))
    st.markdown("**Last rows**")
    show_table(frame.tail(10))

    st.markdown("**Column inventory**")
    st.caption(
        "**Stored as** is how the file holds the value; **Detected** is the app's reading of those values "
        "and changes nothing. To convert a column, use Data Cleaning's Type conversion tab."
    )
    st.caption("Distinct is the file's own count; the bracketed number is after trimming spaces.")
    show_table(
        dtype_table(profile),
        column_config={
            "Column": st.column_config.TextColumn(width="medium"),
            "Stored as": st.column_config.TextColumn(width="small"),
            "Detected": st.column_config.TextColumn(width="medium"),
            "Non-null": st.column_config.NumberColumn(width="small"),
            "Missing %": st.column_config.NumberColumn(width="small"),
            "Distinct": st.column_config.TextColumn(width="medium"),
            "Notes": st.column_config.TextColumn(width="large"),
        },
    )

    st.markdown("**Descriptive statistics**")
    numeric_tab, categorical_tab = st.tabs(["Numeric", "Categorical"])
    with numeric_tab:
        table = numeric_summary_table(profile, frame)
        if table.empty:
            st.info("No numeric columns, so there is nothing to summarise here.")
        else:
            show_table(table)
            st.caption("Identifier columns are excluded: a mean of an ID means nothing.")
            if mean_warning(profile):
                st.caption(mean_warning(profile))
    with categorical_tab:
        table = categorical_summary_table(profile, frame)
        if table.empty:
            st.info("No categorical columns in this dataset.")
        else:
            show_table(table, column_config=summary_columns())
            if any(column.flags.is_multiselect for column in profile.columns):
                st.caption(
                    "Where a cell holds several answers, the most frequent is the most common single "
                    "answer, counted per row."
                )


def _all_values(series):
    limit = st.slider("How many values to show", 5, 100, 25, step=5, key="inspector.limit")
    table = value_frequency(series, limit=limit)
    if table.empty:
        st.info("This column has no values to count.")
    else:
        show_table(table, column_config=summary_columns())


def _inspector(state, profile):
    frame = state.current
    st.caption(
        "Pick any column to see everything about it: what it holds, how it is distributed, "
        "what is wrong with it, and sample rows."
    )
    names = [column.name for column in profile.columns]
    name = st.selectbox("Column", names, key="inspector.column")
    column = profile.column(name)
    series = frame[name]

    st.markdown(f"### `{name}` &nbsp; {kind_badge(column.kind)}", unsafe_allow_html=True)
    metric_row(
        [
            ("Pandas type", column.dtype, "How the file stored it"),
            ("Non-missing", f"{column.non_null:,}", None),
            ("Missing", f"{column.missing:,} ({column.missing_pct:.1f}%)", None),
            (
                "Distinct",
                f"{column.unique:,}",
                f"{column.unique_trimmed:,} after trimming spaces" if column.unique_trimmed else None,
            ),
        ]
    )

    if column.flags.is_likely_id:
        st.caption(
            f"`{name}` is an identifier column: a different value on almost every row, so there is "
            "no distribution to show. Its values are in the Sample rows tab."
        )
    else:
        figure = auto_chart(column, series)
        if figure is not None:
            st.plotly_chart(figure, width="stretch")

    overview_tab, values_tab, quality_tab, samples_tab = st.tabs(
        ["Overview", "All values", "Quality", "Sample rows"]
    )
    with overview_tab:
        if column.flags.is_likely_id:
            st.caption(
                f"`{name}` is an identifier column. There is no mean, median or spread to report for "
                "a record key; the values themselves are in the Sample rows tab."
            )
        else:
            show_table(data_explorer.stat_rows(column, series, state.current))
            st.caption(
                "Only statistics that exist for this type are shown: a mean appears for numeric "
                "columns, frequencies for categorical ones."
            )
    with values_tab:
        _all_values(series)
    with quality_tab:
        show_table(data_explorer.quality_rows(column), column_config=quality_columns())
    with samples_tab:
        if column.flags.is_likely_id:
            st.caption("Every value is different, so the first and last ten sit in one table.")
            show_table(
                pd.DataFrame(
                    {
                        "First 10": series.head(10).astype("string").fillna("—").tolist(),
                        "Last 10": series.tail(10).astype("string").fillna("—").tolist(),
                    }
                )
            )
        else:
            left, right = st.columns(2)
            with left:
                st.markdown("**First 10**")
                st.dataframe(series.head(10), width="stretch")
            with right:
                st.markdown("**Last 10**")
                st.dataframe(series.tail(10), width="stretch")


_IDS = "filter.ids"
_NEXT = "filter.next_id"
_MATCH_ALL = "filter.match_all"


def _new_condition_id():
    number = st.session_state.get(_NEXT, 1)
    st.session_state[_NEXT] = number + 1
    return f"c{number}"


def _condition_ids():
    if _IDS not in st.session_state:
        st.session_state[_IDS] = []
    return st.session_state[_IDS]


def _remove_condition(condition_id):
    ids = st.session_state.get(_IDS, [])
    if condition_id in ids:
        ids.remove(condition_id)
    for key in [key for key in st.session_state if key.startswith(f"filter.{condition_id}.")]:
        del st.session_state[key]
    st.session_state[_IDS] = ids


def _move_condition(condition_id, offset):
    ids = st.session_state.get(_IDS, [])
    if condition_id not in ids:
        return
    position = ids.index(condition_id)
    target = position + offset
    if 0 <= target < len(ids):
        ids[position], ids[target] = ids[target], ids[position]


def _add_condition():
    st.session_state[_IDS].append(_new_condition_id())


def _clear_filters():
    for key in [key for key in st.session_state if key.startswith("filter.")]:
        del st.session_state[key]
    st.session_state[_IDS] = []


def _number_box(where, label, value, key, whole):
    if whole:
        return where.number_input(
            label, value=int(round(value)), step=1, format="%d", key=key, label_visibility="collapsed"
        )
    return where.number_input(label, value=value, key=key, label_visibility="collapsed")


def _value_widgets(frame, column, condition_id, kind):
    if kind == filters.NO_VALUE:
        return None, None

    if kind == filters.NUMBER:
        value = _number_box(
            st, "Value", data_explorer.default_number(column), f"filter.{condition_id}.number",
            filters.integer_like(frame, column.name),
        )
        return value, None

    if kind == filters.NUMBER_RANGE:
        stats = column.numeric
        low = float(stats.minimum) if stats else 0.0
        high = float(stats.maximum) if stats else 1.0
        whole = filters.integer_like(frame, column.name)
        left, right = st.columns(2)
        value = _number_box(left, "From", low, f"filter.{condition_id}.number_lo", whole)
        value_to = _number_box(right, "To", high, f"filter.{condition_id}.number_hi", whole)
        return value, value_to

    if kind == filters.DATE:
        dates = to_datetime(frame[column.name]).dropna()
        default = dates.min().date() if len(dates) else date.today()
        value = st.date_input("Date", value=default, key=f"filter.{condition_id}.date",
                              label_visibility="collapsed")
        return value, None

    if kind == filters.DATE_RANGE:
        dates = to_datetime(frame[column.name]).dropna()
        low = dates.min().date() if len(dates) else date.today()
        high = dates.max().date() if len(dates) else date.today()
        left, right = st.columns(2)
        value = left.date_input("From", value=low, key=f"filter.{condition_id}.date_lo",
                                label_visibility="collapsed")
        value_to = right.date_input("To", value=high, key=f"filter.{condition_id}.date_hi",
                                    label_visibility="collapsed")
        return value, value_to

    if kind == filters.TEXT:
        value = st.text_input("Value", value="", key=f"filter.{condition_id}.text",
                              label_visibility="collapsed")
        return value, None

    options = data_explorer.choice_options(frame, column.name)
    if column.kind is ColumnKind.BOOLEAN:
        options = ["True", "False"]
    if not options or column.unique > data_explorer.CHOICE_LIMIT:
        value = st.text_input("Value", value="", key=f"filter.{condition_id}.text",
                              label_visibility="collapsed")
        return value, None
    keep_valid(f"filter.{condition_id}.choice", options)
    value = st.selectbox("Value", options, key=f"filter.{condition_id}.choice",
                         label_visibility="collapsed")
    if column.kind is ColumnKind.BOOLEAN:
        return (value == "True"), None
    return value, None


def _condition_row(state, profile, condition_id, position):
    frame = state.current
    columns = [column.name for column in profile.columns]
    with st.container(border=True):
        column_box, operator_box, value_box, controls = st.columns([2.4, 2.4, 3.0, 1.3])
        keep_valid(f"filter.{condition_id}.column", columns)
        name = column_box.selectbox(
            "Column", columns, key=f"filter.{condition_id}.column", label_visibility="collapsed"
        )
        column = profile.column(name)

        operators = filters.operators_for(column.kind)
        keys = [operator.key for operator in operators]
        keep_valid(f"filter.{condition_id}.operator", keys)
        operator_key = operator_box.selectbox(
            "Condition",
            keys,
            format_func=lambda key: next(operator.label for operator in operators if operator.key == key),
            key=f"filter.{condition_id}.operator",
            label_visibility="collapsed",
        )

        with value_box:
            value_kind = filters.value_kind(operator_key, column.kind)
            value, value_to = _value_widgets(frame, column, condition_id, value_kind)

        with controls:
            up, down, remove = st.columns(3)
            up.button("", icon=":material/arrow_upward:", key=f"filter.{condition_id}.up",
                      on_click=_move_condition, args=(condition_id, -1),
                      disabled=position == 0, help="Move this condition up")
            down.button("", icon=":material/arrow_downward:", key=f"filter.{condition_id}.down",
                        on_click=_move_condition, args=(condition_id, 1),
                        help="Move this condition down")
            remove.button("", icon=":material/close:", key=f"filter.{condition_id}.remove",
                          on_click=_remove_condition, args=(condition_id,),
                          help="Remove this condition")

    return filters.Condition(column=name, operator=operator_key, value=value, value_to=value_to)


def _filters(state, profile):
    frame = state.current
    st.caption(
        "Filtering only decides which rows are shown here. It does not change the working data, "
        "so every other section keeps seeing the whole file. To clean the data use Data Cleaning, "
        "and to get a subset out use Export & Download."
    )
    st.caption("Conditions are checked against the column type. The counts update as you change them.")

    match_all = (
        st.radio(
            "Match",
            ["All conditions (AND)", "Any condition (OR)"],
            horizontal=True,
            key=_MATCH_ALL,
        )
        == "All conditions (AND)"
    )

    condition_ids = list(_condition_ids())
    if condition_ids:
        st.caption("Column · Condition · Value")
    else:
        with st.container(border=True):
            st.caption("No conditions yet. Add one to filter the rows.")
    conditions: list[filters.Condition] = [
        _condition_row(state, profile, condition_id, position)
        for position, condition_id in enumerate(condition_ids)
    ]
    st.button("＋ Add a condition", key="filter.add", on_click=_add_condition)

    by_name = {column.name: column for column in profile.columns}
    try:
        mask = filters.combined_mask(frame, by_name, conditions, match_all)
    except DAPError as error:
        st.warning(str(error))
        mask = pd.Series(True, index=frame.index)

    filtered = frame[mask]
    before, after = len(frame), len(filtered)
    removed = before - after
    metric_row(
        [
            ("Rows before", f"{before:,}", None),
            ("Rows after", f"{after:,}", None),
            ("Rows removed", f"{removed:,} ({share_text(removed, before)})" if before else "0", None),
            ("Columns", f"{filtered.shape[1]}", None),
        ]
    )
    st.markdown("**Result**")
    if after == 0:
        st.info("No rows match these conditions.")
    else:
        show_table(filtered.head(20))
        if after > 20:
            st.caption(f"First 20 of {after:,} matching rows.")

    st.button("Clear filters", key="filter.clear", on_click=_clear_filters)


ROW_LIMITS = {"First 100": 100, "First 1,000": 1_000, "All rows": None}


@st.cache_data(show_spinner=False, max_entries=4)
def _question_answers(frame, version):
    """Run the 22 questions once per version of the working data."""
    result = answers.answer_all(frame)
    return {
        "roles": result.roles.table(),
        "log": result.log,
        "answers": result.answers,
        "clean_rows": len(result.clean),
    }


def _analysis_questions(state):
    frame = state.current
    try:
        with st.spinner("Answering the 22 questions..."):
            result = _question_answers(frame, state.version)
    except Exception as error:
        st.warning(f"The questions could not be answered on this dataset: {error}")
        return

    for answer in result["answers"]:
        with st.container(border=True):
            st.markdown(f"**Q{answer.number} — {answer.question}**")
            if not answer.answered:
                st.info(
                    "Not answered: this dataset has no column for "
                    f"{', '.join(answer.missing)}. Skipped rather than guessed."
                )
                continue
            st.code(
                "\n".join(line[6:] if line.startswith("      ") else line for line in answer.lines),
                language="text",
            )
            if answer.columns:
                st.caption("Columns used: " + ", ".join(answer.columns))
            if answer.missing:
                st.caption("No column for: " + ", ".join(answer.missing) + " (that part is skipped)")


def render_data_explorer(state):
    profile = state.profile()
    frame = state.current
    page_intro(
        "Data Explorer",
        "The dataset itself: dimensions, columns and types, descriptive statistics, "
        "a full inspection of any single column, and filtering.",
    )
    questions_tab, overview_tab, inspector_tab, filter_tab = remembered_tabs(
        ["Analysis Questions", "Overview", "Column inspector", "Filter"],
        "explorer.tab",
    )
    with questions_tab:
        with guarded("answering the analysis questions"):
            _analysis_questions(state)
    with overview_tab:
        with guarded("building the overview"):
            _overview(state, profile)
    with inspector_tab:
        with guarded("inspecting the column"):
            _inspector(state, profile)
    with filter_tab:
        with guarded("filtering"):
            _filters(state, profile)

# --- The Data Cleaning screen. ---------------------------------------------

def _apply(state, frame, summary):
    state.apply(frame, summary.title, summary.detail, effect=summary.as_dict())
    st.rerun()


def _effect_panel(state):
    effect = state.last_effect
    if not effect or not state.log:
        return
    entry = state.log[-1]
    with st.container(border=True):
        st.markdown(f"**Last step — {effect.get('title', 'a change to the data')}**")
        st.caption(str(effect.get("detail", "")))
        row_change = entry.rows_after - entry.rows_before
        column_change = entry.cols_after - entry.cols_before
        columns = st.columns(4)
        columns[0].metric("Rows", f"{entry.rows_before:,} → {entry.rows_after:,}", f"{row_change:+,}")
        columns[1].metric("Columns", f"{entry.cols_before} → {entry.cols_after}", f"{column_change:+d}")
        columns[2].metric("Cells changed", f"{int(effect.get('cells_changed') or 0):,}")
        columns[3].metric("Rows affected", f"{int(effect.get('rows_affected') or 0):,}")

        before = list(effect.get("before_sample") or [])
        after = list(effect.get("after_sample") or [])
        if before and after:
            st.caption("The column, before and after:")
            show_table(pd.DataFrame({"Before": before, "After": after}))
        elif before:
            st.caption("The values the step removed:")
            show_table(pd.DataFrame({"Removed": before}))


def _nothing_to_do(message):
    st.success(message)


def _missing_tab(state, profile):
    frame = state.current
    with_missing = [column for column in profile.columns if column.missing > 0]
    if not with_missing:
        _nothing_to_do("No missing values left in the working dataset.")
        return

    table = pd.DataFrame(
        {
            "Column": [column.name for column in with_missing],
            "Type": [column.kind.label for column in with_missing],
            "Missing": [column.missing for column in with_missing],
            "Missing %": [round(column.missing_pct, 2) for column in with_missing],
            "Placeholders": [column.flags.placeholder_count for column in with_missing],
        }
    )
    st.markdown("**Every column with gaps**")
    expandable_table(table, key="clean.missing.table", initial=8, noun="columns")

    st.divider()
    scope = st.radio(
        "Apply to", ["One column", "All columns at once"], horizontal=True, key="clean.missing.scope"
    )

    if scope == "One column":
        names = [column.name for column in with_missing]
        keep_valid("clean.missing.column", names)
        name = st.selectbox("Column", names, key="clean.missing.column")
        column = profile.column(name)
        strategies = missing.available_strategies(column.kind)
        keep_valid("clean.missing.strategy", [strategy.key for strategy in strategies])
        strategy_key = st.selectbox(
            "How to handle the gaps",
            [strategy.key for strategy in strategies],
            format_func=lambda key: missing.STRATEGIES[key].label,
            key="clean.missing.strategy",
        )
        st.caption(missing.STRATEGIES[strategy_key].explanation)
        constant = None
        if strategy_key == "constant":
            constant = st.text_input("Value to fill with", key="clean.missing.constant")

        try:
            preview = missing.preview(frame, name, column.kind, strategy_key, constant)
        except DAPError as error:
            st.info(str(error))
            return

        metrics = st.columns(3)
        metrics[0].metric("Cells to fill", f"{preview.cells:,}")
        metrics[1].metric("Rows to delete", f"{preview.rows_removed:,}")
        metrics[2].metric("Fill value", preview.fill or "—")
        if preview.before_sample:
            st.caption("The cells that would change:")
            if preview.after_sample:
                show_table(pd.DataFrame({"Before": preview.before_sample, "After": preview.after_sample}))
            else:
                show_table(pd.DataFrame({"Rows that would go": preview.before_sample}))

        if st.button("Apply to this column", type="primary", key="clean.missing.apply"):
            new_frame, summary = missing.apply(frame, name, column.kind, strategy_key, constant)
            _apply(state, new_frame, summary)
        return

    numeric_options = ["median", "mean", "mode"]
    categorical_options = ["mode", "constant"]
    left, right = st.columns(2)
    with left:
        numeric_key = st.selectbox(
            "Numeric columns get", numeric_options,
            format_func=lambda key: missing.STRATEGIES[key].label, key="clean.missing.numeric",
        )
    with right:
        categorical_key = st.selectbox(
            "Categorical columns get", categorical_options,
            format_func=lambda key: missing.STRATEGIES[key].label, key="clean.missing.categorical",
        )
    constant = "Unknown"
    if categorical_key == "constant":
        constant = st.text_input("Value for categorical gaps", value="Unknown", key="clean.missing.fill")

    blocked = [
        column.name for column in with_missing
        if column.kind not in missing.STRATEGIES[numeric_key if column.kind is ColumnKind.NUMERIC else categorical_key].allowed
    ]
    st.caption(
        f"Columns that will be left alone because the strategy does not fit their type: "
        f"{', '.join(blocked) if blocked else 'none'}."
    )
    if st.button("Fill every column", type="primary", key="clean.missing.apply_all"):
        new_frame, summary = missing.fill_all(frame, profile, numeric_key, categorical_key, constant)
        _apply(state, new_frame, summary)


def _duplicates_tab(state, profile):
    frame = state.current
    st.markdown("**Exact duplicates**")
    exact = duplicates.duplicate_count(frame)
    columns = st.columns(3)
    columns[0].metric("Duplicate rows", f"{exact:,}")
    columns[1].metric("Share of the file", f"{exact / len(frame) * 100:.2f}%" if len(frame) else "0%")
    columns[2].metric("Rows now", f"{len(frame):,}")

    if exact:
        st.caption("Rows that take part in duplication, first copy included:")
        show_table(duplicates.duplicate_examples(frame, limit=8))
        if st.button(f"Remove {exact:,} exact duplicates", type="primary", key="clean.dup.exact"):
            new_frame, summary = duplicates.drop_duplicates(frame)
            _apply(state, new_frame, summary)
    else:
        st.success("No exact duplicate rows.")

    st.divider()
    st.markdown("**Near-duplicates — the same record with a different ID**")
    st.caption(
        "Compare rows while ignoring the columns you choose. Ignoring an ID finds the rows that are the same "
        "respondent twice; ignoring too much also catches rows that are merely similar, so read the count "
        "before removing anything."
    )
    suggested = duplicates.suggested_ignore_columns(profile)
    ignore = st.multiselect(
        "Ignore these columns when comparing",
        options=list(frame.columns),
        default=suggested,
        key="clean.dup.ignore",
        help="Identifier columns are suggested automatically.",
    )
    compared = [name for name in frame.columns if name not in ignore]
    if not compared:
        st.info("Every column is ignored, so there is nothing left to compare.")
        return

    keep_label = st.radio(
        "Which copy to keep",
        list(duplicates.KEEP_LABELS.values()),
        horizontal=True,
        key="clean.dup.keep",
        help="When a group of near-duplicates collapses to one row, this decides which row stays.",
    )
    keep = duplicates.KEEP_LAST if keep_label == duplicates.KEEP_LABELS[duplicates.KEEP_LAST] else duplicates.KEEP_FIRST
    st.caption(
        "The number of rows that go is the same either way; this decides which copy stays, "
        "and the preview below marks it."
    )

    near = duplicates.duplicate_count(frame, compared, keep)
    metrics = st.columns(3)
    metrics[0].metric("Rows that would go", f"{near:,}")
    metrics[1].metric("Columns compared", f"{len(compared)}")
    metrics[2].metric("Rows now", f"{len(frame):,}")

    if near:
        st.caption("Example of the rows this would treat as the same. **Kept** says which copy stays:")
        show_table(duplicates.duplicate_examples(frame, compared, limit=6, keep=keep))
        if st.button(f"Remove {near:,} near-duplicates", key="clean.dup.near"):
            new_frame, summary = duplicates.drop_duplicates(frame, compared, keep)
            _apply(state, new_frame, summary)
    else:
        st.success("No near-duplicates with this choice of columns.")


def _casting_tab(state, profile):
    frame = state.current
    names = [column.name for column in profile.columns]
    keep_valid("clean.cast.column", names)
    name = st.selectbox("Column", names, key="clean.cast.column")
    column = profile.column(name)
    targets = casting.targets_for(column.kind, column.dtype)
    st.caption(
        f"Detected as **{column.kind.label}**, stored as `{column.dtype}`, "
        f"{column.missing:,} missing, {column.distinct_label} distinct values."
    )
    if column.kind in targets:
        st.caption(
            f"The values are already {column.kind.label.lower()}; converting makes the stored type say so."
        )
    if not targets:
        st.info("This column has no values, so there is nothing to convert.")
        return

    keep_valid("clean.cast.target", [target.value for target in targets])
    target_value = st.radio(
        "Convert to",
        [target.value for target in targets],
        format_func=lambda value: ColumnKind(value).label,
        horizontal=True,
        key="clean.cast.target",
    )
    target = ColumnKind(target_value)

    with st.expander("Which conversions are refused, and why"):
        for kind in ColumnKind:
            if kind in targets or kind is column.kind:
                continue
            st.markdown(f"- **{kind.label}**: {casting.refusal_reason(column.kind, kind)}")

    boolean_to_numbers = False
    if column.kind is ColumnKind.BOOLEAN and target is ColumnKind.NUMERIC:
        boolean_to_numbers = st.checkbox(
            "Map true/false to 1/0", key="clean.cast.boolean",
            help="Without this, converting a true/false column to numbers is refused.",
        )

    try:
        preview = casting.preview(frame, name, column.kind, target, boolean_to_numbers)
    except NothingToDo as note:
        st.info(str(note))
        return
    except DAPError as error:
        st.error(str(error))
        return

    metrics = st.columns(3)
    metrics[0].metric("Values that convert", f"{preview.convertible:,}")
    metrics[1].metric("Values that cannot", f"{preview.unconvertible:,}")
    metrics[2].metric("Missing afterwards", f"{column.missing + preview.unconvertible:,}")
    if preview.examples:
        st.caption("Values that are not readable as " + target.label.lower() + ": " + ", ".join(preview.examples))
    st.caption("Before and after:")
    show_table(pd.DataFrame({"Before": preview.before_sample, "After": preview.after_sample}))

    confirm = True
    if preview.loses_data:
        confirm = st.checkbox(
            f"I understand that {preview.unconvertible:,} values become missing",
            key="clean.cast.confirm",
        )
    if st.button("Convert the column", type="primary", key="clean.cast.apply", disabled=not confirm):
        new_frame, summary = casting.cast(frame, name, column.kind, target, confirm, boolean_to_numbers)
        _apply(state, new_frame, summary)


def _text_tab(state, profile):
    frame = state.current
    text_columns = [column.name for column in profile.by_kind(ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN, ColumnKind.TEXT)]
    if not text_columns:
        st.info("This dataset has no text columns.")
        return

    issues = text.text_issue_table(frame, profile)
    st.markdown("**Where the text needs attention**")
    if issues.empty:
        st.success("No padding, placeholders or case differences in the text columns.")
    else:
        expandable_table(issues, key="clean.text.table", initial=8, noun="columns")

    with st.container(border=True):
        st.markdown("**1 · Trim spaces**")
        chosen = st.multiselect("Columns", text_columns, key="clean.text.trim.cols", default=[])
        affected = sum(text.count_padding(frame, name) for name in chosen) if chosen else 0
        st.caption(f"{affected:,} cells would change.")
        if st.button("Trim spaces", key="clean.text.trim.apply", disabled=not chosen):
            new_frame, summary = text.trim_whitespace(frame, chosen)
            _apply(state, new_frame, summary)

    with st.container(border=True):
        st.markdown("**2 · Unify capitalisation**")
        chosen = st.multiselect("Columns", text_columns, key="clean.text.case.cols", default=[])
        mode = st.radio("Write them in", list(text.CASE_MODES), format_func=lambda key: text.CASE_MODES[key],
                        horizontal=True, key="clean.text.case.mode")
        affected = sum(text.count_case_changes(frame, name, mode) for name in chosen) if chosen else 0
        st.caption(f"{affected:,} cells would change.")
        if st.button("Convert the case", key="clean.text.case.apply", disabled=not chosen):
            new_frame, summary = text.change_case(frame, chosen, mode)
            _apply(state, new_frame, summary)

    with st.container(border=True):
        st.markdown("**3 · Treat placeholder words as missing**")
        chosen = st.multiselect("Columns", text_columns, key="clean.text.ph.cols", default=[])
        found = sorted({token for name in text_columns for token in text.placeholder_tokens_present(frame, name)})
        tokens = st.multiselect(
            "Words that mean 'no answer'", sorted(set(PLACEHOLDER_TOKENS) | set(found)),
            default=found, key="clean.text.ph.tokens",
        )
        typed = st.text_input(
            "A value of your own, treated as missing too",
            value="",
            key="clean.text.ph.custom",
            help=(
                "Type it exactly as the column holds it, such as -3 or 999. It joins the words "
                "above and becomes missing with them."
            ),
        ).strip()
        words = list(tokens) + ([typed] if typed else [])
        if typed and chosen:
            places = [
                f"{name} ({count:,})"
                for name in chosen
                if (count := text.count_placeholders(frame, name, [typed]))
            ]
            if places:
                st.caption(f"'{typed}' sits in {', '.join(places)} and would become missing.")
            else:
                st.warning(
                    f"'{typed}' does not appear in {', '.join(chosen)} exactly as typed, so it would "
                    "change nothing. Check the spelling, or the spaces around it."
                )
        affected = sum(text.count_placeholders(frame, name, words) for name in chosen) if chosen and words else 0
        st.caption(f"{affected:,} cells would become missing.")
        # Nothing to do is a closed button, never a click that changes nothing.
        if st.button("Turn them into missing", key="clean.text.ph.apply", disabled=not chosen or affected == 0):
            new_frame, summary = text.placeholders_to_missing(frame, chosen, words)
            _apply(state, new_frame, summary)


def _suggestion_phrase(suggestion):
    if suggestion.kind == outliers.NON_NEGATIVE:
        return suggestion.describe()
    return f"must be {suggestion.describe()}"


def _use_suggestion(name, suggestion):
    st.session_state[f"clean.outliers.rule.{name}"] = suggestion.kind
    if suggestion.kind == outliers.BOUNDED:
        st.session_state[f"clean.outliers.low.{name}"] = suggestion.low
        st.session_state[f"clean.outliers.high.{name}"] = suggestion.high


def _bound_box(where, label, value, key, whole):
    if whole:
        return where.number_input(label, value=float(value), step=1.0, format="%.0f", key=key)
    return where.number_input(label, value=float(value), step=1.0, key=key)


def _rule_editor(state, name, column):
    frame = state.current
    with st.container(border=True):
        st.markdown("**Rule for this column**")
        st.caption(
            "A rule says which values the column can possibly hold. It is yours to state: the app "
            "suggests one from the column's type, name and values, and applies nothing until you pick it."
        )
        suggestion = outliers.suggest_rule(column, frame[name])
        if suggestion is not None:
            caught = outliers.invalid_info(frame, name, column.kind, suggestion)
            worst = sorted(pd.Series(caught.table["Value"]).unique(), reverse=True)[:5]
            examples = ", ".join(number_text(value) for value in worst)
            st.warning(
                f"Suggested rule: this column {_suggestion_phrase(suggestion)}. It would catch "
                f"{caught.count:,} value{'' if caught.count == 1 else 's'} "
                f"({caught.share:.2f}% of the column)"
                + (f", for example {examples}" if examples else "")
                + ". Nothing is applied until you use it."
            )
            st.button(
                "Use the suggested rule",
                key=f"clean.outliers.use.{name}",
                on_click=_use_suggestion,
                args=(name, suggestion),
            )

        kind = st.selectbox(
            "Rule",
            list(outliers.RULE_LABELS),
            format_func=lambda key: outliers.RULE_LABELS[key],
            key=f"clean.outliers.rule.{name}",
        )
        if kind != outliers.BOUNDED:
            return outliers.Rule(kind)

        numbers = to_numeric(frame[name]).dropna()
        whole = integer_like(frame, name)
        low = float(numbers.min()) if len(numbers) else 0.0
        high = float(numbers.max()) if len(numbers) else 1.0
        left, right = st.columns(2)
        low = _bound_box(left, "Lowest allowed value", low, f"clean.outliers.low.{name}", whole)
        high = _bound_box(right, "Highest allowed value", high, f"clean.outliers.high.{name}", whole)
        if low > high:
            st.warning("The lowest allowed value is above the highest. Swap the two bounds.")
            return outliers.Rule(outliers.NO_RULE)
        return outliers.Rule(kind, float(low), float(high))


def _invalid_stage(state, profile, name, column, rule):
    frame = state.current
    st.markdown("**Stage 1 · Domain validation**")
    st.caption(
        f"Rule: **{rule.describe()}**. A value that breaks it is impossible, not merely unusual, "
        "so statistics cannot help here."
    )
    info = outliers.invalid_info(frame, name, column.kind, rule, column.flags.is_likely_id)
    metrics = st.columns(2)
    metrics[0].metric("Invalid values", f"{info.count:,}")
    metrics[1].metric("Share of the column", f"{info.share:.2f}%")

    if not rule.is_set():
        st.info(
            "No rule is set for this column, so nothing is flagged as invalid. State a rule above "
            "if these values have a domain."
        )
        return
    if info.count == 0:
        st.success("Every value fits the rule.")
        return

    st.caption("The values that break the rule, with the reason:")
    expandable_table(
        info.table, key=f"clean.outliers.invalid.table.{name}", initial=6, noun="values"
    )
    action = st.radio(
        "What to do with the invalid values",
        ["Replace them with missing", "Delete those rows", "Leave them for review"],
        key="clean.outliers.invalid.action",
    )
    if st.button(
        "Apply to the invalid values",
        type="primary",
        key="clean.outliers.invalid.apply",
        disabled=action.startswith("Leave"),
    ):
        if action.startswith("Replace"):
            new_frame, summary = outliers.replace_invalid(frame, profile, name, rule)
        else:
            new_frame, summary = outliers.remove_invalid_rows(frame, profile, name, rule)
        _apply(state, new_frame, summary)


def _statistical_stage(state, profile, name, column, rule):
    frame = state.current
    st.markdown("**Stage 2 · Statistical outliers (IQR rule)**")
    try:
        info = outliers.outlier_info(frame, name, column.kind, column.flags.is_likely_id, rule)
    except InvalidOperationError as error:
        st.info(str(error))
        return
    st.caption(
        f"The fences come from the {info.tested:,} values that passed stage 1, so an impossible value "
        "cannot stretch them and hide a real outlier."
    )
    if info.collapsed:
        st.caption(
            "More than half of these values sit on the same number, so the quartiles collapse onto it "
            "and the fence equals that number: the IQR rule cannot separate anything. A yes/no column "
            "is never flagged this way."
        )
    metrics = st.columns(4)
    metrics[0].metric("Statistical outliers", f"{info.count:,}")
    metrics[1].metric("Share of the column", f"{info.share:.2f}%")
    metrics[2].metric("Lower fence", f"{info.lower:,.2f}")
    metrics[3].metric("Upper fence", f"{info.upper:,.2f}")

    if info.count == 0:
        st.success("No value sits outside the fences.")
        return

    st.caption("The values outside the fences, with the reason:")
    expandable_table(
        outliers.outlier_values(frame, name, column.kind, column.flags.is_likely_id, rule),
        key=f"clean.outliers.stat.table.{name}",
        initial=6,
        noun="values",
    )
    action = st.radio(
        "What to do with the statistical outliers",
        ["Cap them at the fence", "Delete those rows", "Keep them"],
        key="clean.outliers.stat.action",
    )
    if st.button(
        "Apply to the statistical outliers",
        type="primary",
        key="clean.outliers.stat.apply",
        disabled=action.startswith("Keep"),
    ):
        if action.startswith("Cap"):
            new_frame, summary = outliers.cap_outliers(frame, profile, name, rule)
        else:
            new_frame, summary = outliers.remove_outliers(frame, profile, name, rule)
        _apply(state, new_frame, summary)


def _outliers_tab(state, profile):
    frame = state.current
    if not profile.numeric_columns:
        st.info("This dataset has no numeric columns, so there are no outliers to look for.")
        return

    table = outliers.outlier_table(frame, profile)
    if table.empty:
        st.info("The numeric columns here are identifiers, which are not measured.")
        return
    st.markdown("**Outliers per numeric column (IQR rule)**")
    expandable_table(table, key="clean.outliers.table", initial=8, noun="columns")
    st.caption("A first look at every numeric column. Choose one below to check it in two stages.")

    names = table["Column"].tolist()
    keep_valid("clean.outliers.column", names)
    name = st.selectbox("Column", names, key="clean.outliers.column")
    column = profile.column(name)

    rule = _rule_editor(state, name, column)
    st.divider()
    _invalid_stage(state, profile, name, column, rule)
    st.divider()
    _statistical_stage(state, profile, name, column, rule)


def _history_tab(state):
    if not state.log:
        st.info("Nothing has been changed yet. Every operation you apply is recorded here.")
        return
    table = pd.DataFrame(
        {
            "#": list(range(1, len(state.log) + 1)),
            "When": [entry.at for entry in state.log],
            "Step": [entry.title for entry in state.log],
            "Detail": [entry.detail for entry in state.log],
            "Rows": [f"{entry.rows_before:,} → {entry.rows_after:,}" for entry in state.log],
            "Columns": [f"{entry.cols_before} → {entry.cols_after}" for entry in state.log],
        }
    )
    show_table(table)

    left, right = st.columns(2)
    with left:
        if st.button("Undo the last step", key="clean.history.undo"):
            if state.undo():
                st.rerun()
    with right:
        if st.button("Back to the uploaded file", key="clean.history.reset"):
            state.reset()
            st.rerun()
    st.caption(
        "Undo steps back one operation at a time. 'Back to the uploaded file' throws away every change "
        "and starts again from the file as it was read."
    )


def render_cleaning(state):
    profile = state.profile()
    page_intro(
        "Data Cleaning",
        "Every operation is previewed before it runs, refused when it does not fit the column type, "
        "and recorded so you can see the effect and undo it.",
    )
    _effect_panel(state)

    missing_tab, duplicates_tab, casting_tab, text_tab, outliers_tab, history_tab = remembered_tabs(
        ["Missing values", "Duplicates", "Type conversion", "Text hygiene", "Outliers", "History"],
        "clean.tab",
    )
    with missing_tab:
        with guarded("handling missing values"):
            _missing_tab(state, profile)
    with duplicates_tab:
        with guarded("checking duplicates"):
            _duplicates_tab(state, profile)
    with casting_tab:
        with guarded("converting a column"):
            _casting_tab(state, profile)
    with text_tab:
        with guarded("cleaning text"):
            _text_tab(state, profile)
    with outliers_tab:
        with guarded("checking outliers"):
            _outliers_tab(state, profile)
    with history_tab:
        with guarded("showing the history"):
            _history_tab(state)

# --- The Exploratory Data Analysis screen. ---------------------------------

def _summary(state, profile, frame):
    st.markdown("**Numeric columns**")
    numeric = numeric_summary_table(profile, frame)
    if numeric.empty:
        st.info("No numeric columns, so there is nothing to summarise here.")
    else:
        expandable_table(numeric, key="eda.summary.numeric", initial=8, noun="columns")
        if mean_warning(profile):
            st.caption(mean_warning(profile))

    st.markdown("**Categorical columns**")
    categorical = categorical_summary_table(profile, frame)
    if categorical.empty:
        st.info("No categorical columns in this dataset.")
    else:
        expandable_table(categorical, key="eda.summary.categorical", initial=8, noun="columns")
        if any(column.flags.is_multiselect for column in profile.columns):
            st.caption(
                "Where a cell holds several answers, the most frequent is the most common single "
                "answer, counted per row."
            )


def _frequencies(state, profile, frame):
    names = [column.name for column in profile.columns]
    keep_valid("eda.freq.column", names)
    name = st.selectbox("Column", names, key="eda.freq.column")
    limit = st.slider("Values to show", 5, 50, 15, step=5, key="eda.freq.limit")
    include_missing = st.checkbox("Include missing values", key="eda.freq.missing")

    table = frequency.value_frequency(frame[name], limit=limit, include_missing=include_missing)
    if table.empty:
        st.info("This column has no values to count.")
        return
    show_table(table)
    st.plotly_chart(
        value_bar(
            [str(value) for value in table["Value"]],
            [float(value) for value in table["Count"]],
            f"Most frequent values in {name}",
            "Rows",
            name,
        ),
        width="stretch",
    )


def _group_by(state, profile, frame):
    names = [column.name for column in profile.columns]
    categorical = [column.name for column in profile.by_kind(ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN)]
    by = st.multiselect(
        "Group by",
        names,
        default=categorical[:1],
        key="eda.group.by",
        help="One or more columns. Each combination of values becomes a group.",
    )
    measurable = correlation.measurable_columns(profile)
    default_target = measurable[0] if measurable else names[0]
    keep_valid("eda.group.target", names)
    target = st.selectbox(
        "Summarise", names, index=names.index(default_target), key="eda.group.target"
    )
    kind = profile.column(target).kind
    aggregations = groupby.aggregations_for(kind)
    keep_valid("eda.group.agg", [aggregation.key for aggregation in aggregations])
    preferred = "mean" if any(item.key == "mean" for item in aggregations) else "count"
    keep_valid("eda.group.agg", [item.key for item in aggregations])
    aggregation = st.selectbox(
        "Aggregation",
        [item.key for item in aggregations],
        index=[item.key for item in aggregations].index(preferred),
        format_func=lambda key: next(item.label for item in aggregations if item.key == key),
        key="eda.group.agg",
    )
    limit = st.slider("Groups to show", 5, 50, 15, step=5, key="eda.group.limit")

    if not by:
        st.info("Choose at least one column to group by.")
        return

    table = groupby.group_aggregate(frame, by, target, kind, aggregation, limit)
    show_table(table)
    st.caption(
        f"One row per combination of {', '.join(by)}. A row whose group column is empty appears as its "
        f"own group, shown as —. Empty values in '{target}' are skipped, so a mean uses only the rows "
        "that hold a number. Sorted by the summary column, largest first."
    )
    if aggregation not in ("count", "nunique") and table.shape[0] > 1:
        value_column = groupby.summary_column(aggregation)
        numbers = pd.to_numeric(table[value_column], errors="coerce")
        pairs = [
            (" / ".join(as_text(table.iloc[row][column]) for column in by), float(value))
            for row, value in enumerate(numbers)
            if pd.notna(value)
        ]
        if pairs:
            st.plotly_chart(
                value_bar(
                    [label for label, _ in pairs],
                    [value for _, value in pairs],
                    f"{value_column} by {', '.join(by)}",
                ),
                width="stretch",
            )


def _correlation(state, profile, frame):
    measurable = correlation.measurable_columns(profile)
    if len(measurable) < 2:
        st.info("Correlation needs at least two numeric columns that are not identifiers.")
        return
    chosen = st.multiselect(
        "Numeric columns", measurable, default=measurable[: min(8, len(measurable))], key="eda.corr.columns"
    )
    method = st.radio(
        "Method",
        list(correlation.METHODS),
        format_func=lambda key: correlation.METHODS[key],
        horizontal=True,
        key="eda.corr.method",
    )
    if len(chosen) < 2:
        st.info("Choose at least two columns.")
        return

    matrix = correlation.correlation_matrix(frame, chosen, method)
    st.plotly_chart(heatmap(matrix, f"Correlation between {len(matrix.columns)} columns"), width="stretch")
    st.caption(
        f"Each coefficient uses only the rows where both columns hold a number, and needs at least "
        f"{correlation.MIN_POINTS} such rows; a pair with fewer is left blank. The Rows column says how "
        "many rows stand behind each number."
    )
    st.markdown("**Strongest pairs**")
    counts = correlation.pair_counts(frame, list(matrix.columns))
    show_table(correlation.strongest_pairs(matrix, limit=10, counts=counts))


def _relationships(state, profile, frame):
    names = [column.name for column in profile.columns]
    measurable = correlation.measurable_columns(profile)
    categorical = [column.name for column in profile.by_kind(ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN)]
    comparable = [
        column.name
        for column in profile.columns
        if not column.flags.is_likely_id and column.kind is not ColumnKind.EMPTY
    ]
    if len(comparable) < 2:
        st.info(
            "This dataset has no two columns that can be compared: it holds no measured numbers and "
            "no categories, only identifiers or empty columns."
        )
        return
    default_first = measurable[0] if measurable else comparable[0]
    default_second = next(
        (name for name in categorical if name != default_first),
        next((name for name in comparable if name != default_first), comparable[-1]),
    )

    left, right = st.columns(2)
    keep_valid("eda.rel.x", names)
    first = left.selectbox("First column", names, index=names.index(default_first), key="eda.rel.x")
    keep_valid("eda.rel.y", names)
    second = right.selectbox("Second column", names, index=names.index(default_second), key="eda.rel.y")
    st.caption("Two numbers get a correlation, a category and a number get grouped averages, two categories get a crosstab.")

    result = relationships.analyse_pair(frame, profile, first, second)
    st.markdown(f"**{result.method}**")
    # The Pearson block speaks through its Measure/Value table, not a sentence.
    if result.method != "Correlation (Pearson)":
        st.markdown(result.summary)
    if not result.table.empty:
        show_table(result.table)
    if result.chart_labels:
        st.plotly_chart(
            value_bar(result.chart_labels, result.chart_values, result.chart_title),
            width="stretch",
        )
    if result.note:
        st.caption(result.note)


def _multi_select(state, profile, frame):
    text_columns = [column.name for column in profile.by_kind(ColumnKind.CATEGORICAL, ColumnKind.TEXT)]
    if not text_columns:
        st.info("No text or categorical columns to split.")
        return

    detected = [column.name for column in profile.columns if column.flags.is_multiselect]
    ordered = detected + [name for name in text_columns if name not in set(detected)]
    keep_valid("eda.multi.column", ordered)
    name = st.selectbox(
        "Column",
        ordered,
        key="eda.multi.column",
        help="Columns where one cell holds several answers, such as 'Python;SQL'.",
    )
    column = profile.column(name)
    separator = st.text_input("Separator", value=column.flags.multiselect_delimiter or ";", key="eda.multi.separator")
    limit = st.slider("Answers to show", 5, 40, 15, step=5, key="eda.multi.limit")

    table = frequency.multi_select_counts(frame[name], separator, limit)
    show_table(table)
    st.plotly_chart(
        value_bar(
            [str(value) for value in table["Answer"]],
            [float(value) for value in table["Mentions"]],
            f"Answers inside {name}",
            "Mentions",
            name,
        ),
        width="stretch",
    )


def render_eda(state):
    profile = state.profile()
    frame = state.current
    page_intro(
        "Exploratory Data Analysis",
        "Statistics, frequencies, grouping, correlation and relationships, computed on the working dataset.",
    )

    tabs = st.tabs(["Summary", "Frequencies", "Group by", "Correlation", "Relationships", "Multi-select"])
    with tabs[0]:
        with guarded("summarising the columns"):
            _summary(state, profile, frame)
    with tabs[1]:
        with guarded("counting values"):
            _frequencies(state, profile, frame)
    with tabs[2]:
        with guarded("grouping the data"):
            _group_by(state, profile, frame)
    with tabs[3]:
        with guarded("computing correlations"):
            _correlation(state, profile, frame)
    with tabs[4]:
        with guarded("comparing two columns"):
            _relationships(state, profile, frame)
    with tabs[5]:
        with guarded("counting answers inside cells"):
            _multi_select(state, profile, frame)

# --- The Visualization screen. ---------------------------------------------

NONE = "(none)"


def _pick_single(chart, slot, profile, avoid= ()):
    options = builder.offered(profile, slot)
    if not options:
        st.info(builder.slot_reason(slot, profile))
        return None
    names = [column.name for column in options]
    choices = names if slot.required else [NONE, *names]
    key = f"viz.{chart.key}.{slot.key}"
    keep_valid(key, choices)
    if key not in st.session_state:
        default = next((name for name in names if name not in avoid), names[0])
        st.session_state[key] = default if slot.required else NONE
    picked = st.selectbox(slot.label, choices, key=key)
    return None if picked == NONE else picked


def _pick_many(chart, slot, profile):
    options = builder.offered(profile, slot)
    if len(options) < 2:
        st.info(builder.slot_reason(slot, profile))
        return []
    names = [column.name for column in options]
    key = f"viz.{chart.key}.{slot.key}"
    stored = [name for name in st.session_state.get(key, []) if name in names]
    if len(stored) < 2:
        st.session_state[key] = names[: min(4, len(names))]
    return st.multiselect(slot.label, names, key=key)


def _downloads(figure, chart, chosen):
    stamp = "|".join([chart.key, *[f"{key}={value}" for key, value in sorted(chosen.items())]])
    slug = f"{chart.key}-" + "-".join(
        str(value).replace(" ", "_") for value in chosen.values() if isinstance(value, str)
    )
    png_key = f"viz.png.{hash(stamp)}"

    left, right = st.columns([1, 1])
    with left:
        if st.button("Prepare PNG", key="viz.png.prepare"):
            try:
                st.session_state[png_key] = figure_to_png(figure)
            except ExportError as error:
                st.session_state.pop(png_key, None)
                st.error(str(error))
        if st.session_state.get(png_key):
            st.download_button(
                "Download PNG",
                data=st.session_state[png_key],
                file_name=f"{slug or chart.key}.png",
                mime="image/png",
                key="viz.png.download",
            )
        else:
            st.caption("PNG gives a picture for a report or a slide.")
    with right:
        st.download_button(
            "Download interactive HTML",
            data=figure_to_html(figure),
            file_name=f"{slug or chart.key}.html",
            mime="text/html",
            key="viz.html.download",
        )
        st.caption("HTML keeps the chart interactive: hover, zoom and legend clicks still work offline.")


def _record(state, figure, chart, chosen, note):
    gallery = st.session_state.setdefault("viz.gallery", {})
    if st.session_state.get("viz.gallery.version") != state.version:
        gallery.clear()
        st.session_state["viz.gallery.version"] = state.version
    title = f"{chart.label}: " + ", ".join(
        str(value) if not isinstance(value, list) else "+".join(str(item) for item in value)
        for value in chosen.values()
    )
    key = f"{chart.key}|" + "|".join(f"{name}={value}" for name, value in sorted(chosen.items()))
    gallery[key] = {"title": title, "figure": figure, "note": note}
    while len(gallery) > 12:
        gallery.pop(next(iter(gallery)))


def render_visualization(state):
    profile = state.profile()
    frame = state.current

    page_intro(
        "Visualization",
        "Seven chart types, drawn on the working dataset, so a chart always matches the data as it is now.",
    )

    labels = [chart.label for chart in builder.CHART_TYPES]
    choice = st.selectbox("Chart type", labels, key="viz.type")
    chart = builder.CHART_TYPES[labels.index(choice)]
    st.caption(f"**Needs:** {chart.needs}")

    with guarded("drawing the chart"):
        chosen: dict[str, object] = {}
        for slot in chart.slots:
            if slot.many:
                picked = _pick_many(chart, slot, profile)
                if picked:
                    chosen[slot.key] = picked
                continue
            name = _pick_single(chart, slot, profile, avoid=tuple(str(value) for value in chosen.values()))
            if name is None and slot.required:
                return
            if name:
                chosen[slot.key] = name

        options: dict[str, object] = {}
        if chart.key == "histogram":
            options["bins"] = st.slider("Bins", 5, 60, 30, step=5, key="viz.histogram.bins")
        if chart.key == "bar":
            options["top_n"] = st.slider("Values to show", 5, 30, 15, step=5, key="viz.bar.top_n")
        if chart.key == "pie":
            options["slices"] = st.slider("Slices", 3, 12, 6, key="viz.pie.slices")

        try:
            figure, note = builder.build(chart, frame, profile, chosen, options)
        except NothingToDo as note_text:
            st.info(str(note_text))
            return
        except DAPError as error:
            st.error(str(error))
            return

        st.plotly_chart(figure, width="stretch", config={"displaylogo": False})
        st.caption(note)
        st.caption(f"Drawn on the working dataset: {len(frame):,} rows · {frame.shape[1]} columns.")
        _record(state, figure, chart, chosen, note)
        _downloads(figure, chart, chosen)

# --- The Data Preprocessing screen. ----------------------------------------

TECHNIQUES = {
    steps.MISSING: "Fills the gaps in one column, or in every numeric or every categorical column at once.",
    steps.LABEL: "Turns each category into a whole number, 0, 1, 2 … in alphabetical order.",
    steps.ONEHOT: "Gives each category its own column of 0s and 1s.",
    steps.STANDARD: "Centres a numeric column on 0 with a spread of 1: (value − mean) ÷ standard deviation.",
    steps.MINMAX: "Maps a numeric column onto the range 0 to 1: (value − minimum) ÷ (maximum − minimum).",
}


def _step_controls(kind, profile):
    st.caption(TECHNIQUES[kind])

    if kind == steps.MISSING:
        scope = st.radio(
            "Apply to",
            ["One column", "All numeric columns", "All categorical columns"],
            horizontal=True,
            key="prep.missing.scope",
        )
        if scope != "One column":
            scope_key = "numeric" if scope.startswith("All numeric") else "categorical"
            strategy_key = st.selectbox(
                "How to fill the gaps",
                steps.strategies_for_scope(scope_key),
                format_func=lambda key: steps.MISSING_STRATEGIES[key],
                key="prep.missing.strategy.all",
            )
            constant = ""
            if strategy_key == "constant":
                constant = st.text_input("Fill value", key="prep.missing.constant.all")
            return Step(kind=kind, strategy=strategy_key, constant=constant, scope=scope_key)

        columns = steps.eligible(profile, steps.MISSING)
        if not columns:
            st.info("No column in this dataset has a missing value.")
            return None
        names = [column.name for column in columns]
        keep_valid("prep.missing.column", names)
        name = st.selectbox("Column", names, key="prep.missing.column")
        column = profile.column(name)
        strategies = steps.strategies_for(column)
        strategy_key = st.selectbox(
            "How to fill the gaps",
            strategies,
            format_func=lambda key: steps.MISSING_STRATEGIES[key],
            key="prep.missing.strategy",
        )
        constant = ""
        if strategy_key == "constant":
            constant = st.text_input("Fill value", key="prep.missing.constant")
        st.caption(f"{column.missing:,} empty cells in '{name}' ({column.missing_pct:.1f}%).")
        return Step(kind=kind, column=name, strategy=strategy_key, constant=constant)

    columns = steps.eligible(profile, kind)
    if not columns:
        st.info(preprocessing.no_columns_reason(kind))
        return None
    names = [column.name for column in columns]
    key = f"prep.{kind}.column"
    keep_valid(key, names)
    label = "Column to encode" if kind in (steps.LABEL, steps.ONEHOT) else "Column to scale"
    name = st.selectbox(label, names, key=key)
    column = profile.column(name)
    if kind in (steps.LABEL, steps.ONEHOT):
        st.caption(f"{column.distinct_label} distinct values in '{name}'.")
    else:
        st.caption(f"'{name}' runs from {column.numeric.minimum:,.4g} to {column.numeric.maximum:,.4g}.")
    return Step(kind=kind, column=name)


def _recipe(state):
    pipeline = state.preprocessing
    if not len(pipeline):
        st.info("The recipe is empty. Add a technique above and the matrix appears here.")
        return

    st.markdown("**The recipe, in the order it runs**")
    for index, step in enumerate(list(pipeline.steps)):
        left, right = st.columns([5, 1])
        left.markdown(f"`{index + 1}` {step.label}")
        if right.button("Remove", key=f"prep.remove.{index}"):
            pipeline.remove(index)
            st.rerun()
    if st.button("Clear the recipe", key="prep.clear"):
        pipeline.clear()
        st.rerun()


def _result(state):
    profile = state.profile()
    frame = state.current
    pipeline = state.preprocessing
    if not len(pipeline):
        return

    try:
        built = pipeline.build(frame, profile)
    except DAPError as error:
        st.error(str(error))
        return

    st.divider()
    st.markdown("**The matrix this recipe produces**")
    metric_row(
        [
            ("Rows", f"{built.rows:,}", None),
            ("Columns", f"{built.columns}", f"from {frame.shape[1]}"),
            ("Steps", f"{len(pipeline)}", None),
            ("Empty cells left", f"{int(built.matrix.isna().sum().sum()):,}", None),
        ]
    )

    table = pd.DataFrame(
        {
            "Step": [result.step.label for result in built.results],
            "Columns": [
                f"{result.columns_before} → {result.columns_after}" for result in built.results
            ],
            "What changed": [result.detail for result in built.results],
        }
    )
    show_table(
        table,
        column_config={
            "Step": st.column_config.TextColumn(width="medium"),
            "Columns": st.column_config.TextColumn(width="small"),
            "What changed": st.column_config.TextColumn(width="large"),
        },
    )

    st.markdown("**Before and after**")
    left, right = st.columns(2)
    with left:
        st.caption(f"Working data — {frame.shape[0]:,} rows × {frame.shape[1]} columns")
        show_table(frame.head(5), height=220)
    with right:
        st.caption(f"Matrix — {built.rows:,} rows × {built.columns} columns")
        show_table(built.matrix.head(5), height=220)

    for note in built.notes:
        st.caption(note)


def _recipe_screen(state, profile):
    dropped = state.preprocessing.prune(profile)
    if dropped:
        st.warning("Removed steps whose column is no longer in the data: " + "; ".join(dropped) + ".")

    with st.container(border=True):
        st.markdown("**Add a technique**")
        labels = [steps.KIND_LABELS[kind] for kind in steps.KIND_LABELS]
        chosen = st.selectbox("Technique", labels, key="prep.kind")
        kind = [key for key, label in steps.KIND_LABELS.items() if label == chosen][0]
        step = _step_controls(kind, profile)
        confirmed_large_onehot = False
        onehot_warning = None
        if step is not None and kind == steps.ONEHOT:
            onehot_warning = steps.onehot_limit_warning(step, profile)
            if onehot_warning:
                st.warning(onehot_warning)
                st.caption("This is a warning, not a hard stop. Confirm below to include all of the columns.")
                unique = profile.column(step.column).unique
                confirmed_large_onehot = st.checkbox(
                    f"I understand, add all {unique:,} columns",
                    key=f"prep.onehot.confirm.{step.column}.{unique}",
                )

        if step is not None and st.button("Add to the recipe", key="prep.add"):
            if onehot_warning and not confirmed_large_onehot:
                st.warning(onehot_warning)
            else:
                try:
                    steps.check(step, profile)
                except DAPError as error:
                    st.error(str(error))
                else:
                    state.preprocessing.add(step)
                    st.rerun()

    with st.container(border=True):
        _recipe(state)

    with guarded("building the preprocessing matrix"):
        _result(state)


def _last_split(state):
    effect = state.last_effect
    if not effect or not effect.get("new_columns"):
        return
    if not state.log or state.log[-1].title != effect.get("title"):
        return
    with st.container(border=True):
        st.markdown(f"**Last split — {effect.get('title', 'a column was split')}**")
        st.caption(str(effect.get("detail", "")))
        st.markdown("The columns it added: " + ", ".join(f"`{name}`" for name in effect["new_columns"]))
        st.caption(
            "Each one holds 1 where the row gave that answer, 0 where the row answered something else, "
            "and is empty where the row gave no answer at all. Every other section now reads them as "
            "numeric columns."
        )


def _split_tab(state, profile):
    frame = state.current
    columns = multiselect.eligible(profile)
    if not columns:
        st.info(
            "No text or categorical column here can be split. The step needs a column where one cell "
            "holds several answers, such as 'Python;SQL'."
        )
        return

    names = [column.name for column in columns]
    preferred = multiselect.suggested_column(frame, columns)
    if st.session_state.get("prep.split.column") not in names:
        st.session_state["prep.split.column"] = preferred
    name = st.selectbox(
        "Column to split",
        names,
        index=names.index(preferred),
        key="prep.split.column",
        help="A column where one cell holds several answers. Columns the app already flagged as "
        "multi-select are listed first.",
    )
    column = profile.column(name)
    st.caption(
        f"As stored today: {column.distinct_label} distinct cell values and {column.missing:,} empty "
        "cells. The answers inside those cells are counted below."
    )

    detected = (
        column.flags.multiselect_delimiter
        or multiselect.suggested_separator(frame[name])
        or ";"
    )
    separator = st.text_input(
        "Separator between the answers",
        value=detected,
        key=f"prep.split.separator.{name}",
        help="Any text works: ';', ',', ' | ' or a whole word. Answers are trimmed, so ' Java' and "
        "'Java' count as one.",
    )

    try:
        listed = multiselect.answers(frame, name, separator)
    except DAPError as error:
        st.info(str(error))
        return

    highest = min(multiselect.MAX_ANSWERS, len(listed))
    default_keep = min(highest, 10)
    keep = st.slider(
        "Answers to keep, most frequent first",
        1,
        highest,
        default_keep,
        key=f"prep.split.keep.{name}.{len(listed)}",
        help=f"Each answer you keep becomes its own column. At most {multiselect.MAX_ANSWERS} are kept "
        "in one step; the rest are reported as dropped, never lost silently.",
    )
    chosen = multiselect.plan(frame, name, separator, keep)

    metric_row(
        [
            ("Distinct answers", f"{len(chosen.answers):,}", f"in '{name}'"),
            ("Columns this adds", f"{chosen.columns}", f"replacing '{name}'"),
            ("Answers dropped", f"{len(chosen.dropped):,}", "listed below"),
            ("Rows with no answer", f"{chosen.unanswered:,}", "left empty, not 0"),
        ]
    )

    st.markdown("**Every answer, most frequent first**")
    expandable_table(chosen.table(), key="prep.split.table", initial=10, noun="answers")
    if chosen.dropped:
        shown = ", ".join(f"{answer.text} ({answer.rows:,} rows)" for answer in chosen.dropped[:8])
        more = " and more" if len(chosen.dropped) > 8 else ""
        st.caption(
            f"Dropped by this cut: {shown}{more}. Raise the slider to keep more of them; nothing is "
            "dropped without being listed here."
        )

    st.caption(
        f"A row with no answer at all ({chosen.unanswered:,} of {chosen.rows:,}) stays empty in every new "
        "column, so it never reads as 'no' to all of them. A row that answered but did not pick this "
        "answer gets 0."
    )
    st.caption(
        "The new columns are named '<column>_<answer>'; a name already used in the data gets '_2', "
        "'_3' and so on."
    )

    st.markdown("**The first rows, as they will look**")
    view = multiselect.preview(frame, chosen)
    show_table(view.iloc[:, : 1 + min(chosen.columns, 8)])
    if chosen.columns > 8:
        st.caption(f"The table shows the first 8 of the {chosen.columns} new columns.")

    if st.button(
        f"Split '{name}' into {chosen.columns} yes/no column{'' if chosen.columns == 1 else 's'}",
        type="primary",
        key="prep.split.apply",
    ):
        new_frame, summary = multiselect.apply(frame, name, separator, keep)
        state.apply(new_frame, summary.title, summary.detail, effect=summary.as_dict())
        st.rerun()


def render_preprocessing(state):
    profile = state.profile()
    page_intro(
        "Data Preprocessing",
        "Split a multi-select column into one yes/no column per answer, then build the matrix with "
        "missing data handling, Label Encoding, One-Hot Encoding, StandardScaler and MinMaxScaler.",
    )

    recipe_tab, split_tab = remembered_tabs(
        ["The matrix recipe", "Split a multi-select column"], "prep.tab"
    )
    with recipe_tab:
        _recipe_screen(state, profile)
    with split_tab:
        _last_split(state)
        with guarded("splitting a multi-select column"):
            _split_tab(state, profile)

# --- The Export & Download screen. -----------------------------------------


def _cleaned(state):
    frame = state.current
    st.markdown("**Cleaned dataset**")
    st.caption(
        f"{frame.shape[0]:,} rows × {frame.shape[1]} columns, after {len(state.log)} cleaning step(s). "
        "This is the working data every screen uses."
    )
    log = export.cleaning_log(state)
    left, middle, right = st.columns(3)
    with left:
        st.download_button(
            "Download CSV",
            data=frame_to_csv(frame),
            file_name=f"{export.stem(state)}-cleaned.csv",
            mime="text/csv",
            key="export.cleaned.csv",
        )
    with middle:
        sheets = {"Data": frame}
        if not log.empty:
            sheets["Cleaning log"] = log
        st.download_button(
            "Download Excel",
            data=frames_to_excel(sheets),
            file_name=f"{export.stem(state)}-cleaned.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="export.cleaned.xlsx",
        )
    with right:
        st.caption("The Excel file carries a Cleaning log sheet with every step.")


def _matrix(state):
    pipeline = state.preprocessing
    st.markdown("**Preprocessed matrix**")
    if not len(pipeline):
        st.caption(
            "No preprocessing recipe yet. Build one in Data Preprocessing and the matrix appears here."
        )
        return
    try:
        built = pipeline.build(state.current, state.profile())
    except DAPError as error:
        st.error(str(error))
        return

    st.caption(
        f"{built.rows:,} rows × {built.columns} columns from {len(pipeline)} step(s): "
        + "; ".join(pipeline.recipe())
    )
    left, right = st.columns(2)
    with left:
        st.download_button(
            "Download matrix CSV",
            data=frame_to_csv(built.matrix),
            file_name=f"{export.stem(state)}-matrix.csv",
            mime="text/csv",
            key="export.matrix.csv",
        )
    with right:
        st.download_button(
            "Download matrix Excel",
            data=frames_to_excel({"Matrix": built.matrix, "Recipe": pd.DataFrame({"Step": pipeline.recipe()})}),
            file_name=f"{export.stem(state)}-matrix.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="export.matrix.xlsx",
        )


def _report(state, quality, comparison):
    st.markdown("**Analysis report**")
    st.caption(
        "Dataset overview, every column, the numeric and categorical summaries, the correlation matrix, "
        "the cleaning history, the quality findings and the preprocessing recipe."
    )
    charts = list(st.session_state.get("viz.gallery", {}).values())
    sections = report_builder.build_sections(
        name=state.name,
        profile=state.profile(),
        frame=state.current,
        log=state.log,
        quality=quality,
        comparison=comparison,
        recipe=state.preprocessing.recipe(),
        charts=[entry["title"] for entry in charts],
    )
    signature = f"{state.key}|{state.version}|{len(state.preprocessing)}|{len(charts)}"
    cache_key = f"export.report.{signature}"
    if cache_key not in st.session_state:
        try:
            st.session_state[cache_key] = (
                report_builder.to_html(f"{state.name} — analysis report", sections),
                report_builder.to_pdf(f"{state.name} — analysis report", sections),
            )
        except DAPError as error:
            st.error(str(error))
            return
    html, pdf = st.session_state[cache_key]

    left, right = st.columns(2)
    with left:
        st.download_button(
            "Download report PDF",
            data=pdf,
            file_name=f"{export.stem(state)}-report.pdf",
            mime="application/pdf",
            key="export.report.pdf",
        )
    with right:
        st.download_button(
            "Download report HTML",
            data=html,
            file_name=f"{export.stem(state)}-report.html",
            mime="text/html",
            key="export.report.html",
        )
    st.caption(f"{len(sections)} sections · {len(pdf) / 1024:,.0f} KB PDF")


def _charts():
    st.markdown("**Generated visualizations**")
    gallery = st.session_state.get("viz.gallery", {})
    if not gallery:
        st.caption(
            "No charts yet. Every chart you draw in Visualization is collected here, ready to download."
        )
        return

    st.caption(f"{len(gallery)} chart(s) from the Visualization section.")
    pngs: dict[str, bytes] = st.session_state.get("export.pngs", {})
    left, right = st.columns(2)
    with left:
        if st.button("Prepare PNG files", key="export.prepare.pngs"):
            prepared: dict[str, bytes] = {}
            for key, entry in gallery.items():
                try:
                    prepared[key] = figure_to_png(entry["figure"])
                except DAPError as error:
                    st.error(str(error))
                    prepared = {}
                    break
            st.session_state["export.pngs"] = prepared
            pngs = prepared
    with right:
        if pngs:
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
                for key, entry in gallery.items():
                    data = pngs.get(key)
                    if data:
                        bundle.writestr(f"{entry['title']}.png", data)
            st.download_button(
                "Download all as PNG (zip)",
                data=buffer.getvalue(),
                file_name="charts.zip",
                mime="application/zip",
                key="export.charts.zip",
            )

    for index, (key, entry) in enumerate(gallery.items()):
        with st.expander(entry["title"], expanded=False):
            st.caption(entry.get("note", ""))
            st.plotly_chart(entry["figure"], width="stretch", config={"displaylogo": False})
            columns = st.columns(2)
            with columns[0]:
                if pngs.get(key):
                    st.download_button(
                        "Download PNG",
                        data=pngs[key],
                        file_name=f"{entry['title']}.png",
                        mime="image/png",
                        key=f"export.chart.png.{index}",
                    )
                else:
                    st.caption("Press Prepare PNG files above to get the picture.")
            with columns[1]:
                st.download_button(
                    "Download HTML",
                    data=figure_to_html(entry["figure"]),
                    file_name=f"{entry['title']}.html",
                    mime="text/html",
                    key=f"export.chart.html.{index}",
                )


def _quality(state, quality, comparison):
    st.markdown("**Data quality report**")
    st.caption(
        "Before the cleaning and now, with every finding that is still open. The score starts at 100 "
        f"and takes off {quality_checks.PENALTY[quality_checks.Severity.HIGH]} per high finding "
        f"(at most {quality_checks.CAP[quality_checks.Severity.HIGH]}), "
        f"{quality_checks.PENALTY[quality_checks.Severity.MEDIUM]} per medium "
        f"(at most {quality_checks.CAP[quality_checks.Severity.MEDIUM]}) and "
        f"{quality_checks.PENALTY[quality_checks.Severity.LOW]} per low "
        f"(at most {quality_checks.CAP[quality_checks.Severity.LOW]}); notes do not count."
    )

    metric_row(
        [
            ("Quality score", f"{quality.score}/100", "Grade " + quality.grade),
            ("Findings", f"{len(quality.issues)}", None),
            ("Empty cells", f"{state.profile().missing_cells:,}", None),
            ("Duplicate rows", f"{state.profile().duplicate_rows:,}", None),
        ]
    )
    show_table(comparison)

    if quality.issues:
        rows = [
            (
                f"{issue.severity.value} · {issue.category}",
                issue.title,
                issue.detail,
            )
            for issue in quality.issues
        ]
        wrapped_rows(rows, key="export.quality.table", initial=6, noun="findings")
    else:
        st.success("No quality findings left: no empty cells, no duplicates, no placeholders, no outliers.")

    sections = [
        report_builder.Section(
            "Data quality",
            [
                f"Quality score {quality.score}/100 (grade {quality.grade}).",
                f"{len(quality.issues)} finding(s) still open.",
            ],
            [("Before cleaning and now", comparison)],
        )
    ]
    if quality.issues:
        sections.append(
            report_builder.Section(
                "Findings",
                [],
                [
                    (
                        "What is still worth fixing",
                        pd.DataFrame(
                            {
                                "Severity": [issue.severity.value for issue in quality.issues],
                                "Finding": [issue.title for issue in quality.issues],
                                "Detail": [issue.detail for issue in quality.issues],
                            }
                        ),
                    )
                ],
            )
        )
    st.download_button(
        "Download quality report (HTML)",
        data=report_builder.to_html(f"{state.name} — data quality report", sections),
        file_name=f"{export.stem(state)}-quality.html",
        mime="text/html",
        key="export.quality.html",
    )


def render_export(state):
    page_intro(
        "Export & Download",
        "The cleaned dataset, the preprocessing matrix, the analysis report, the charts and the "
        "data quality report — all built from the data as it is now.",
    )

    before = profile_dataset(state.original, name=state.name)
    after = state.profile()
    quality = quality_checks.with_grade(quality_checks.build(after, state.current))
    comparison = quality_checks.comparison(before, after, state.current)

    with st.container(border=True):
        _cleaned(state)
    with st.container(border=True):
        _matrix(state)
    with st.container(border=True):
        _report(state, quality, comparison)
    with st.container(border=True):
        _charts()
    with st.container(border=True):
        _quality(state, quality, comparison)
