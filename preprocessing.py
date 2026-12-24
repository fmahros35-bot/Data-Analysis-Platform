"""The logic behind the Data Preprocessing section: the multi-select split, the
five preprocessing steps and the recipe that runs them."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from shared import (
    ChangeSummary, ColumnKind, ColumnProfile, InvalidOperationError, NothingToDo, clean_text,
    to_numeric
)

from shared import Part


# --- The five preprocessing techniques -------------------------------------

MISSING = "missing"
LABEL = "label"
ONEHOT = "onehot"
STANDARD = "standard"
MINMAX = "minmax"

KIND_LABELS = {
    MISSING: "Missing data handling",
    LABEL: "Label Encoding",
    ONEHOT: "One-Hot Encoding",
    STANDARD: "StandardScaler",
    MINMAX: "MinMaxScaler",
}

CATEGORY_KINDS = (ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN)
NUMERIC_KINDS = (ColumnKind.NUMERIC,)

MAX_LABEL_VALUES = 50
MAX_ONEHOT_VALUES = 30

MISSING_STRATEGIES = {
    "mean": "Mean of the column",
    "median": "Median of the column",
    "mode": "Most frequent value",
    "constant": "A value you type",
    "drop": "Remove those rows",
}


@dataclass(frozen=True)


class Step:

    kind: str
    column: str | None = None
    strategy: str = ""
    constant: str = ""
    scope: str = "column"

    @property
    def title(self):
        return KIND_LABELS[self.kind]

    @property
    def label(self):
        if self.kind == MISSING:
            if self.scope == "numeric":
                target = "every numeric column"
            elif self.scope == "categorical":
                target = "every categorical column"
            else:
                target = self.column or ""
            if self.strategy == "constant":
                return f"Fill gaps in {target} with '{self.constant}'"
            if self.strategy == "drop":
                return f"Remove rows where {target} is missing"
            return f"Fill gaps in {target} with the {MISSING_STRATEGIES[self.strategy].lower()}"
        if self.kind == ONEHOT:
            return f"One-Hot encode {self.column}"
        if self.kind == LABEL:
            return f"Label encode {self.column}"
        if self.kind == STANDARD:
            return f"Standardise {self.column}"
        return f"Min-max scale {self.column}"


@dataclass


class StepResult:

    step: Step
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
    detail: str
    notes: list[str] = field(default_factory=list)


def step_eligible(profile, kind):
    columns: list[ColumnProfile] = []
    for column in profile.columns:
        if column.kind is ColumnKind.EMPTY:
            continue
        if kind == MISSING:
            if column.missing > 0:
                columns.append(column)
            continue
        if column.flags.is_likely_id:
            continue
        if kind in (LABEL, ONEHOT):
            if column.kind in CATEGORY_KINDS:
                columns.append(column)
            continue
        if kind in (STANDARD, MINMAX):
            if column.kind in NUMERIC_KINDS and not column.flags.is_constant:
                columns.append(column)
    return columns


def strategies_for(column):
    if column.kind is ColumnKind.NUMERIC:
        return ["mean", "median", "mode", "constant", "drop"]
    return ["mode", "constant", "drop"]


def strategies_for_scope(scope):
    if scope == "numeric":
        return ["mean", "median", "mode", "constant"]
    return ["mode", "constant"]


def check(step, profile):
    if step.kind == MISSING and step.scope != "column":
        if step.strategy in ("mean", "median") and step.scope != "numeric":
            raise InvalidOperationError(
                f"The {step.strategy} only exists for numbers, so it cannot fill categorical columns. "
                "Use the most frequent value, or a value you type."
            )
        kind = ColumnKind.NUMERIC if step.scope == "numeric" else ColumnKind.CATEGORICAL
        if not step_eligible(profile, MISSING) or not any(c.kind in (NUMERIC_KINDS if kind is ColumnKind.NUMERIC else CATEGORY_KINDS) for c in step_eligible(profile, MISSING)):
            raise InvalidOperationError(
                f"No {kind.label.lower()} column in this dataset has a gap to fill."
            )
        if step.strategy == "constant" and not str(step.constant).strip():
            raise InvalidOperationError("Type the value to fill the gaps with.")
        return

    name = step.column
    if not name:
        raise InvalidOperationError("Choose a column first.")
    if not profile.has_column(name):
        raise InvalidOperationError(f"'{name}' is no longer in the dataset. Choose the column again.")
    column = profile.column(name)

    if step.kind == MISSING:
        if step.strategy not in strategies_for(column):
            raise InvalidOperationError(
                f"'{name}' is {column.kind.label.lower()}, so the mean and median do not apply to it. "
                "Use the most frequent value, a value you type, or remove those rows."
            )
        if step.strategy == "constant" and not str(step.constant).strip():
            raise InvalidOperationError("Type the value to fill the gaps with.")
        if column.missing == 0:
            raise InvalidOperationError(f"'{name}' has no missing values, so there is nothing to fill.")
        return

    if column.flags.is_likely_id:
        raise InvalidOperationError(
            f"'{name}' is an identifier, a different value on almost every row. Encoding or scaling it "
            "would invent a number with no meaning, so it is left out."
        )

    if step.kind in (LABEL, ONEHOT) and column.kind not in CATEGORY_KINDS:
        raise InvalidOperationError(
            f"'{name}' is {column.kind.label.lower()}. {KIND_LABELS[step.kind]} works on categorical "
            "columns only; numbers are scaled instead, not encoded."
        )

    if step.kind == LABEL and column.unique > MAX_LABEL_VALUES:
        raise InvalidOperationError(
            f"'{name}' has {column.unique:,} distinct values, which is too many to treat as categories. "
            "Group the rare values first, or leave the column as text."
        )

    if step.kind in (STANDARD, MINMAX) and column.kind not in NUMERIC_KINDS:
        raise InvalidOperationError(
            f"'{name}' is {column.kind.label.lower()}. {KIND_LABELS[step.kind]} works on numeric columns "
            "only; categories are encoded instead, not scaled."
        )

    if step.kind in (STANDARD, MINMAX) and column.flags.is_constant:
        raise InvalidOperationError(
            f"'{name}' holds one value everywhere, so scaling it would divide by zero. Nothing to scale."
        )

    if step.kind in (STANDARD, MINMAX) and column.flags.non_numeric_count:
        # The build refuses this column for the same reason, so it is refused here,
        # before the step can enter the recipe and break the matrix section.
        what = "standardise" if step.kind == STANDARD else "scale"
        raise InvalidOperationError(
            _unreadable_reason(name, column.flags.non_numeric_count, what)
        )

    return None


def onehot_limit_warning(step, profile):
    """Explain the large one-hot result so the UI can require an explicit confirmation."""
    if step.kind != ONEHOT or not step.column or not profile.has_column(step.column):
        return None
    column = profile.column(step.column)
    if column.unique <= MAX_ONEHOT_VALUES:
        return None
    return (
        f"'{step.column}' has {column.unique:,} distinct values, which would add {column.unique:,} columns. "
        f"One-Hot Encoding is for columns with at most {MAX_ONEHOT_VALUES} values; label encode this "
        "one, or group its rare values first."
    )


def apply_step(frame, profile, step):
    check(step, profile)
    before = frame.copy()

    if step.kind == MISSING and step.scope != "column":
        out, detail = _fill_scope(before, profile, step)
    elif step.kind == MISSING:
        out, detail = _fill_column(before, profile, step)
    elif step.kind == LABEL:
        out, detail = _label(before, step)
    elif step.kind == ONEHOT:
        out, detail = _onehot(before, step)
    elif step.kind == STANDARD:
        out, detail = _standard(before, step)
    else:
        out, detail = _minmax(before, step)

    result = StepResult(
        step=step,
        rows_before=int(before.shape[0]),
        rows_after=int(out.shape[0]),
        columns_before=int(before.shape[1]),
        columns_after=int(out.shape[1]),
        detail=detail,
    )
    return out, result


def _fill_column(frame, profile, step):
    name = str(step.column)
    column = profile.column(name)
    filled = int(frame[name].isna().sum())

    if step.strategy == "drop":
        out = frame[frame[name].notna()].copy()
        return out, f"{filled:,} rows removed where {name} was empty."

    if step.strategy == "constant":
        out = frame.copy()
        if column.kind is ColumnKind.NUMERIC:
            value = pd.to_numeric(pd.Series([step.constant]), errors="coerce").iloc[0]
            if pd.isna(value):
                raise InvalidOperationError(
                    f"'{name}' is numeric, so the fill value must be a number, not '{step.constant}'."
                )
            out[name] = to_numeric(out[name]).fillna(float(value))
            return out, f"{filled:,} gaps filled with {value}."
        out[name] = out[name].astype("string").fillna(step.constant)
        return out, f"{filled:,} gaps filled with '{step.constant}'."

    if step.strategy == "mode":
        values = frame[name].dropna()
        if values.empty:
            raise InvalidOperationError(f"'{name}' has no values to take a most frequent value from.")
        mode = values.astype(str).mode().iloc[0]
        out = frame.copy()
        if column.kind is ColumnKind.NUMERIC:
            out[name] = to_numeric(out[name]).fillna(float(mode))
        else:
            out[name] = out[name].astype("string").fillna(mode)
        return out, f"{filled:,} gaps filled with the most frequent value '{mode}'."

    numbers = to_numeric(frame[name]).dropna()
    if numbers.empty:
        raise InvalidOperationError(f"'{name}' has no numbers to take an average from.")
    value = float(numbers.mean() if step.strategy == "mean" else numbers.median())
    out = frame.copy()
    out[name] = to_numeric(out[name]).fillna(value)
    left = int(out[name].isna().sum())
    return out, f"{filled:,} gaps filled with the {step.strategy} {value:,.4g}; {left:,} left empty."


def _fill_scope(frame, profile, step):
    out = frame.copy()
    filled = 0
    fell_back = 0
    for column in step_eligible(profile, MISSING):
        if step.scope == "numeric" and column.kind not in NUMERIC_KINDS:
            continue
        if step.scope == "categorical" and column.kind not in CATEGORY_KINDS:
            continue
        strategy = step.strategy
        if strategy in ("mean", "median") and column.kind not in NUMERIC_KINDS:
            strategy = "mode"
        if strategy != step.strategy:
            fell_back += 1
        one = Step(kind=MISSING, column=column.name, strategy=strategy, constant=step.constant)
        out, line = _fill_column(out, profile_dataset_for(out, profile), one)
        filled += 1
    detail = f"{KIND_LABELS[MISSING]} on {step.scope} columns: {filled} column(s) filled."
    if fell_back:
        detail += f" {fell_back} column(s) could not take a {step.strategy} and got the most frequent value instead."
    return out, detail


def profile_dataset_for(frame, profile):
    from dashboard import profile_dataset

    return profile_dataset(frame, name=profile.name)


def _unreadable_reason(name, unreadable, what):
    return (
        f"'{name}' holds {unreadable:,} value(s) that are not numbers, so it cannot be "
        f"{what}d without losing them. Convert or clean the column first."
    )


def _refuse_unreadable(column, numbers, name, what):
    unreadable = int((numbers.isna() & column.notna()).sum())
    if unreadable:
        raise InvalidOperationError(_unreadable_reason(name, unreadable, what))


def _label(frame, step):
    name = str(step.column)
    out = frame.copy()
    values = out[name].astype("string")
    categories = sorted(value for value in values.dropna().unique())
    mapping = {value: index for index, value in enumerate(categories)}
    out[name] = values.map(mapping).astype("Int64")
    example = ", ".join(f"{key}={value}" for key, value in list(mapping.items())[:2])
    return out, f"{len(mapping)} categories became 0–{len(mapping) - 1} ({example}, ...)."


def _onehot(frame, step):
    name = str(step.column)
    out = frame.copy()
    values = out[name].astype("string").fillna("(missing)")
    dummies = pd.get_dummies(values, prefix=name, dtype="int8")
    clash = [column for column in dummies.columns if column in out.columns and column != name]
    if clash:
        raise InvalidOperationError(
            f"Encoding '{name}' would create column(s) that already exist: {', '.join(clash[:3])}. "
            "Rename those columns first."
        )
    position = list(out.columns).index(name)
    before = out.iloc[:, :position]
    after = out.iloc[:, position + 1 :]
    out = pd.concat([before, dummies, after], axis=1)
    return out, f"{name} replaced by {dummies.shape[1]} 0/1 columns."


def _standard(frame, step):
    name = str(step.column)
    out = frame.copy()
    numbers = to_numeric(out[name])
    _refuse_unreadable(out[name], numbers, name, "standardise")
    mean = float(numbers.mean())
    std = float(numbers.std(ddof=0))
    if std == 0 or pd.isna(std):
        raise InvalidOperationError(f"'{name}' does not vary, so it cannot be standardised.")
    out[name] = (numbers - mean) / std
    return out, f"centred on {mean:,.4g} with a spread of {std:,.4g}."


def _minmax(frame, step):
    name = str(step.column)
    out = frame.copy()
    numbers = to_numeric(out[name])
    _refuse_unreadable(out[name], numbers, name, "scale")
    low, high = float(numbers.min()), float(numbers.max())
    if high == low:
        raise InvalidOperationError(f"'{name}' does not vary, so it cannot be scaled.")
    out[name] = (numbers - low) / (high - low)
    return out, f"mapped {low:,.4g}–{high:,.4g} onto 0–1."

# --- Splitting a multi-select column ---------------------------------------

MAX_ANSWERS = 30
SEPARATOR_CANDIDATES = (";", "|", ",", "/")


@dataclass(frozen=True)


class Answer:

    text: str
    rows: int
    share: float


@dataclass


class SplitPlan:

    column: str
    separator: str
    answers: list[Answer]
    kept: list[Answer]
    dropped: list[Answer]
    names: list[tuple[str, str]]
    answered: int
    unanswered: int

    @property
    def columns(self):
        return len(self.kept)

    @property
    def rows(self):
        return self.answered + self.unanswered

    @property
    def added_names(self):
        return [name for _, name in self.names]

    def table(self):
        created = dict(self.names)
        return pd.DataFrame(
            {
                "Answer": [answer.text for answer in self.answers],
                "Rows": [answer.rows for answer in self.answers],
                "Share of rows that answered %": [round(answer.share, 2) for answer in self.answers],
                "New column": [created.get(answer.text, "dropped") for answer in self.answers],
            }
        )


def suggested_separator(series):
    values = clean_text(series).dropna().astype(str)
    if values.empty:
        return None
    best, share = None, 0.0
    for candidate in SEPARATOR_CANDIDATES:
        found = float(values.str.contains(candidate, regex=False).mean())
        if found > share:
            best, share = candidate, found
    return best


def split_eligible(profile):
    usable = [
        column
        for column in profile.columns
        if column.kind in (ColumnKind.CATEGORICAL, ColumnKind.TEXT)
        and not column.flags.is_likely_id
        and column.non_null > 0
    ]
    detected = [column for column in usable if column.flags.is_multiselect]
    rest = [column for column in usable if not column.flags.is_multiselect]
    return detected + rest


def suggested_column(frame, columns):
    for column in columns:
        if column.flags.is_multiselect:
            return column.name
    for column in columns:
        if suggested_separator(frame[column.name]):
            return column.name
    return columns[0].name if columns else None


def _separator_text(separator):
    text = str(separator if separator is not None else "")
    if not text.strip():
        raise InvalidOperationError(
            "Type the text that sits between two answers in one cell, such as ';' or ','."
        )
    return text


def _tokens(value, separator):
    if pd.isna(value):
        return None
    parts = tuple(part.strip() for part in str(value).split(separator) if part.strip())
    return parts or None


def _row_tokens(series, separator):
    return [_tokens(value, separator) for value in clean_text(series).tolist()]


def answers(frame, column, separator):
    separator = _separator_text(separator)
    if column not in frame.columns:
        raise InvalidOperationError(f"'{column}' is no longer in the dataset. Choose the column again.")

    rows = _row_tokens(frame[column], separator)
    answered = [tokens for tokens in rows if tokens]
    if not answered:
        raise InvalidOperationError(f"Every cell in '{column}' is empty, so there is no answer to split.")
    if not any(len(tokens) > 1 for tokens in answered):
        other = suggested_separator(frame[column])
        hint = f" This column uses '{other}'." if other and other != separator else ""
        raise NothingToDo(
            f"No cell in '{column}' holds '{separator}', so there is nothing to split.{hint}"
        )

    counts: dict[str, int] = {}
    for tokens in answered:
        for answer in set(tokens):
            counts[answer] = counts.get(answer, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0].lower(), item[0]))
    return [
        Answer(text=text, rows=count, share=count / len(answered) * 100)
        for text, count in ordered
    ]


def _unique_name(base, taken):
    if base not in taken:
        return base
    suffix = 2
    while f"{base}_{suffix}" in taken:
        suffix += 1
    return f"{base}_{suffix}"


def plan(frame, column, separator, keep):
    separator = _separator_text(separator)
    listed = answers(frame, column, separator)
    keep = int(keep)
    if keep < 1:
        raise InvalidOperationError("Keep at least one answer, or the step would leave no column behind.")
    if keep > MAX_ANSWERS:
        raise InvalidOperationError(
            f"Keeping {keep} answers would add {keep} columns. Keep at most {MAX_ANSWERS} of them, "
            "the most frequent ones; the rest are reported as dropped."
        )

    kept = listed[:keep]
    dropped = listed[keep:]
    taken = {str(name) for name in frame.columns if name != column}
    names: list[tuple[str, str]] = []
    for answer in kept:
        name = _unique_name(f"{column}_{answer.text}", taken)
        taken.add(name)
        names.append((answer.text, name))

    rows = _row_tokens(frame[column], separator)
    answered = sum(1 for tokens in rows if tokens)
    return SplitPlan(
        column=column,
        separator=separator,
        answers=listed,
        kept=kept,
        dropped=dropped,
        names=names,
        answered=answered,
        unanswered=len(rows) - answered,
    )


def split(frame, chosen):
    out = frame.copy()
    rows = _row_tokens(out[chosen.column], chosen.separator)
    position = list(out.columns).index(chosen.column)
    created = {}
    for answer, name in chosen.names:
        created[name] = pd.array(
            [pd.NA if tokens is None else int(answer in tokens) for tokens in rows], dtype="Int64"
        )
    out = out.drop(columns=[chosen.column])
    for offset, (_, name) in enumerate(chosen.names):
        out.insert(position + offset, name, created[name])
    return out


def preview(frame, chosen, limit=6):
    head = frame.head(limit)
    original = head[[chosen.column]].astype("string").fillna("—")
    created = split(head, chosen)
    return pd.concat([original, created[chosen.added_names]], axis=1)


def _short_list(names, limit=5):
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def apply(frame, column, separator, keep):
    chosen = plan(frame, column, separator, keep)
    out = split(frame, chosen)
    detail = (
        f"{len(chosen.answers):,} distinct answers in '{column}', separated by '{chosen.separator}'. "
        f"Kept the {len(chosen.kept)} most frequent"
    )
    if chosen.dropped:
        detail += f" and dropped {len(chosen.dropped)}: {_short_list([answer.text for answer in chosen.dropped])}."
    else:
        detail += "."
    detail += (
        f" {chosen.unanswered:,} of {chosen.rows:,} rows had no answer at all and stay empty in every "
        "new column rather than reading as 0."
    )
    summary = ChangeSummary(
        title=f"Split '{column}' into {chosen.columns} yes/no column{'' if chosen.columns == 1 else 's'}",
        detail=detail,
        rows_affected=chosen.answered,
        cells_changed=chosen.columns * chosen.answered,
        column=column,
        new_columns=list(chosen.added_names),
    )
    return out, summary

# --- The recipe ------------------------------------------------------------

@dataclass


class BuildResult:

    matrix: pd.DataFrame
    results: list[StepResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def rows(self):
        return int(self.matrix.shape[0])

    @property
    def columns(self):
        return int(self.matrix.shape[1])


@dataclass


class Pipeline:

    steps: list[Step] = field(default_factory=list)

    def __len__(self):
        return len(self.steps)

    def add(self, step):
        self.steps.append(step)

    def remove(self, index):
        if 0 <= index < len(self.steps):
            self.steps.pop(index)

    def clear(self):
        self.steps.clear()

    def prune(self, profile):
        kept: list[Step] = []
        dropped: list[str] = []
        for step in self.steps:
            if step.column and not profile.has_column(step.column):
                dropped.append(step.label)
                continue
            kept.append(step)
        self.steps = kept
        return dropped

    def recipe(self):
        return [f"{number}. {step.label}" for number, step in enumerate(self.steps, start=1)]

    def build(self, frame, profile):
        working = frame.copy()
        current_profile = profile
        result = BuildResult(matrix=working)

        for step in self.steps:
            working, outcome = steps.apply_step(working, current_profile, step)
            result.results.append(outcome)
            current_profile = steps.profile_dataset_for(working, current_profile)

        result.matrix = working
        result.notes = _notes(result.matrix, profile)
        return result


def _notes(matrix, original):
    notes: list[str] = []
    text_columns = [
        name
        for name in matrix.columns
        if matrix[name].dtype == object or pd.api.types.is_string_dtype(matrix[name])
    ]
    if text_columns:
        shown = ", ".join(text_columns[:4])
        more = f" and {len(text_columns) - 4} more" if len(text_columns) > 4 else ""
        notes.append(
            f"{len(text_columns)} column(s) are still text ({shown}{more}); encode or drop them before "
            "using the matrix in a model."
        )
    remaining = int(matrix.isna().sum().sum())
    if remaining:
        notes.append(f"{remaining:,} cells in the matrix are still empty.")
    else:
        notes.append("The matrix has no empty cells.")
    identifiers = [column.name for column in original.columns if column.flags.is_likely_id]
    kept = [name for name in identifiers if name in matrix.columns]
    if kept:
        notes.append(f"Identifier column(s) kept as they are: {', '.join(kept)}.")
    return notes


def available_kinds():
    return [steps.MISSING, steps.LABEL, steps.ONEHOT, steps.STANDARD, steps.MINMAX]


def kind_label(kind):
    return KIND_LABELS[kind]




def no_columns_reason(kind):
    if kind in (LABEL, ONEHOT):
        return "This dataset has no categorical column to encode."
    return "This dataset has no numeric column to scale."


steps = Part(__name__, {'eligible': 'step_eligible'})


multiselect = Part(__name__, {'eligible': 'split_eligible'})
