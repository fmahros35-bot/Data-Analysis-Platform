"""The parts every section needs.

Reading a file (CSV or Excel), working out what each column holds, the data
classes those readings are carried in, number formatting, and the working
dataset with its history and undo. Nothing here imports Streamlit or knows
about a screen."""

from __future__ import annotations

import csv
import io
import re
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path

import pandas as pd
from pandas.api import types as ptypes


# --- Settings --------------------------------------------------------------

APP_TITLE = "Data Analysis & Visualization Platform"
APP_TAGLINE = "Upload any CSV or Excel file and analyse it end to end."
APP_ICON = "📊"

MAX_UPLOAD_MB = 500
LARGE_DATASET_ROWS = 200_000
HUGE_DATASET_ROWS = 500_000
CSV_EXTENSIONS = (".csv", ".txt", ".tsv")
EXCEL_EXTENSIONS = (".xlsx", ".xlsm", ".xls")
SUPPORTED_EXTENSIONS = CSV_EXTENSIONS + EXCEL_EXTENSIONS

CSV_ENCODINGS = ("utf-8-sig", "utf-8", "cp1256", "latin-1")
CSV_DELIMITERS = (",", ";", "\t", "|")

PLACEHOLDER_TOKENS = (
    "", "na", "n/a", "n.a.", "nan", "null", "none", "nil", "-", "--", "?",
    "unknown", "not specified", "not applicable", "unspecified", "missing",
    "#n/a", "no answer", "prefer not to say",
)

TRUE_TOKENS = ("true", "yes", "y", "1", "t")
FALSE_TOKENS = ("false", "no", "n", "0", "f")

MULTISELECT_DELIMITERS = (";", "|")

MAX_TOP_VALUES = 10
MAX_SAMPLE_VALUES = 5
MAX_EVERY_VALUE_ROWS = 500
MAX_PREVIEW_ROWS = 100
MAX_CHART_CATEGORIES = 30
DEFAULT_TOP_N = 10
MAX_CORRELATION_COLUMNS = 15
INFERENCE_SAMPLE_ROWS = 5000
DUPLICATE_SAMPLE_ROWS = 200_000
MAX_TABLE_ROWS_IN_REPORT = 25


@dataclass(frozen=True)


class DetectionThresholds:

    numeric_ratio: float = 0.95
    datetime_ratio: float = 0.90
    boolean_ratio: float = 0.99
    categorical_max_unique: int = 50
    categorical_max_ratio: float = 0.30
    id_unique_ratio: float = 0.95
    multiselect_ratio: float = 0.05
    multiselect_min_parts: float = 1.5


DETECTION = DetectionThresholds()

OUTLIER_IQR_FACTOR = 1.5

REPORT_CHART_WIDTH = 900
REPORT_CHART_HEIGHT = 460

# --- Errors the app raises -------------------------------------------------

class DAPError(Exception):
    pass


class DataLoadError(DAPError):
    pass


class EmptyDataError(DAPError):
    pass


class UnsupportedColumnError(DAPError):

    def __init__(self, column, kind, operation, reason, hint=""):
        self.column = column
        self.kind = kind
        self.operation = operation
        self.reason = reason
        self.hint = hint
        message = (
            f"Cannot {operation} on column '{column}': it is detected as {kind}. {reason}"
        )
        if hint:
            message += f" {hint}"
        super().__init__(message)


class InvalidOperationError(DAPError):
    pass


class NothingToDo(DAPError):
    pass


class ExportError(DAPError):
    pass

# --- The data classes everything shares ------------------------------------

class ColumnKind(str, Enum):

    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    TEXT = "text"
    EMPTY = "empty"

    @property
    def label(self):
        return {
            ColumnKind.NUMERIC: "Numeric",
            ColumnKind.CATEGORICAL: "Categorical",
            ColumnKind.BOOLEAN: "Boolean",
            ColumnKind.DATETIME: "Date / time",
            ColumnKind.TEXT: "Text",
            ColumnKind.EMPTY: "No values here",
        }[self]


class Severity(str, Enum):

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


@dataclass(frozen=True)


class NumericStats:

    count: int
    mean: float
    std: float
    minimum: float
    q1: float
    median: float
    q3: float
    maximum: float
    outlier_count: int
    lower_bound: float
    upper_bound: float


@dataclass


class ColumnFlags:

    has_padding: bool = False
    padding_count: int = 0
    has_case_variants: bool = False
    case_variant_count: int = 0
    placeholder_count: int = 0
    non_numeric_count: int = 0
    non_numeric_examples: list[str] = field(default_factory=list)
    is_multiselect: bool = False
    multiselect_delimiter: str | None = None
    multiselect_avg_items: float = 0.0
    is_constant: bool = False
    is_likely_id: bool = False
    stored_as_text: bool = False


@dataclass


class ColumnProfile:

    name: str
    dtype: str
    kind: ColumnKind
    non_null: int
    missing: int
    unique: int
    unique_trimmed: int | None = None
    top_values: list[tuple[str, int]] = field(default_factory=list)
    sample_values: list[str] = field(default_factory=list)
    numeric: NumericStats | None = None
    flags: ColumnFlags = field(default_factory=ColumnFlags)

    @property
    def missing_pct(self):
        total = self.non_null + self.missing
        return (self.missing / total * 100) if total else 0.0

    @property
    def distinct_cell(self):
        if self.unique_trimmed is None:
            return self.unique
        return f"{self.unique:,} ({self.unique_trimmed:,} after trimming)"

    @property
    def distinct_label(self):
        return str(self.distinct_cell)

    @property
    def unique_pct(self):
        total = self.non_null + self.missing
        return (self.unique / total * 100) if total else 0.0

    @property
    def is_numeric(self):
        return self.kind is ColumnKind.NUMERIC

    @property
    def is_categorical(self):
        return self.kind in (ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN)


@dataclass


class DatasetProfile:

    name: str
    rows: int
    columns: list[ColumnProfile]
    memory_bytes: int
    duplicate_rows: int
    total_cells: int
    missing_cells: int
    duplicates_sampled: bool = False

    def column(self, name):
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(name)

    def has_column(self, name):
        return any(column.name == name for column in self.columns)

    def by_kind(self, *kinds):
        return [column for column in self.columns if column.kind in kinds]

    @property
    def numeric_columns(self):
        return self.by_kind(ColumnKind.NUMERIC)

    @property
    def categorical_columns(self):
        return self.by_kind(ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN, ColumnKind.TEXT)

    @property
    def missing_pct(self):
        return (self.missing_cells / self.total_cells * 100) if self.total_cells else 0.0

    @property
    def column_count(self):
        return len(self.columns)


@dataclass(frozen=True)


class QualityIssue:

    category: str
    severity: Severity
    title: str
    detail: str
    column: str | None = None
    affected: int = 0


@dataclass


class QualityReport:

    issues: list[QualityIssue]
    score: int
    grade: str

    def by_severity(self, severity):
        return [issue for issue in self.issues if issue.severity is severity]

    @property
    def counts(self):
        return {
            severity.value: len(self.by_severity(severity))
            for severity in (Severity.HIGH, Severity.MEDIUM, Severity.LOW, Severity.INFO)
        }


@dataclass


class ChangeSummary:

    title: str
    detail: str = ""
    rows_affected: int = 0
    cells_changed: int = 0
    column: str | None = None
    before_sample: list[str] = field(default_factory=list)
    after_sample: list[str] = field(default_factory=list)
    new_columns: list[str] = field(default_factory=list)

    def as_dict(self):
        return {
            "title": self.title,
            "detail": self.detail,
            "rows_affected": self.rows_affected,
            "cells_changed": self.cells_changed,
            "column": self.column,
            "before_sample": list(self.before_sample),
            "after_sample": list(self.after_sample),
            "new_columns": list(self.new_columns),
        }


@dataclass(frozen=True)


class Insight:

    title: str
    detail: str
    area: str = "General"

# --- Formatting ------------------------------------------------------------

MISSING = "—"


def as_text(value):
    if value is None:
        return MISSING
    try:
        if pd.isna(value):
            return MISSING
    except (TypeError, ValueError):
        pass
    return str(value)


def sample(values, limit=5):
    return [as_text(value) for value in list(values)[:limit]]


def share_text(part, whole):
    if whole <= 0:
        return "0%"
    if part >= whole:
        return "100%"
    share = part / whole * 100
    if share > 99.9:
        return "99.9%"
    return f"{share:.1f}%"

def number_text(value):
    if value is None:
        return MISSING
    try:
        if pd.isna(value):
            return MISSING
    except (TypeError, ValueError):
        return str(value)
    number = float(value)
    if abs(number) >= 1000:
        if number.is_integer():
            return f"{number:,.0f}"
        return f"{number:,.2f}"
    if number.is_integer():
        return f"{number:g}"
    return f"{number:.3f}".rstrip("0").rstrip(".")

# --- Working out what a column holds ---------------------------------------

_NUMBER_PATTERN = re.compile(r"^[-+]?[\d,]*\.?\d+(?:[eE][-+]?\d+)?$")
_DATE_HINT_PATTERN = re.compile(r"\d{1,4}[-/.:]\d{1,2}|\d{4}|[A-Za-z]{3,9}\s+\d{1,2}")
_CAMEL_SPLIT = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_ID_TOKENS = frozenset({"id", "uuid", "guid", "index", "rowid", "key"})
_ID_SUFFIX_TOKENS = frozenset({"id", "no", "code"})


def is_text_like(series):
    return ptypes.is_object_dtype(series) or ptypes.is_string_dtype(series)


def clean_text(series):
    cleaned = series.astype("string").str.strip()
    return cleaned.mask(cleaned == "", pd.NA)


_DIGITS = str.maketrans(
    {
        **{chr(0x0660 + digit): str(digit) for digit in range(10)},
        **{chr(0x06F0 + digit): str(digit) for digit in range(10)},
        "\u066b": ".",
        "\u066c": ",",
    }
)


def latin_digits(series):
    return clean_text(series).str.translate(_DIGITS)


def to_numeric(series):
    prepared = latin_digits(series).str.replace(",", "", regex=False)
    return pd.to_numeric(prepared, errors="coerce")


def to_datetime(series):
    prepared = latin_digits(series)
    try:
        return pd.to_datetime(prepared, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(prepared, errors="coerce")


def sample_values(series, limit= INFERENCE_SAMPLE_ROWS):
    non_null = series.dropna()
    if len(non_null) <= limit:
        return non_null
    return non_null.sample(limit, random_state=0)


def _display(value, width= 60):
    text = str(value).strip()
    return text if len(text) <= width else text[: width - 3] + "..."


def numeric_ratio(series):
    sample = sample_values(series)
    if sample.empty:
        return 0.0
    if ptypes.is_numeric_dtype(sample):
        return 1.0
    return float(to_numeric(sample).notna().mean())


def datetime_ratio(series):
    sample = sample_values(series)
    if sample.empty:
        return 0.0
    if ptypes.is_datetime64_any_dtype(sample):
        return 1.0
    text = clean_text(sample).dropna()
    if text.empty:
        return 0.0
    if not text.astype(str).str.contains(_DATE_HINT_PATTERN, regex=True, na=False).any():
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(text.astype(str), errors="coerce", format="mixed")
        except (ValueError, TypeError, OverflowError):
            return 0.0
    return float(parsed.notna().mean())


def boolean_ratio(series):
    sample = clean_text(sample_values(series)).dropna()
    if sample.empty:
        return 0.0
    known = set(TRUE_TOKENS) | set(FALSE_TOKENS)
    return float(sample.astype(str).str.lower().isin(known).mean())


def detect_multiselect(
    series, delimiters= MULTISELECT_DELIMITERS
):
    if not is_text_like(series):
        return False, None, 0.0
    sample = clean_text(sample_values(series)).dropna().astype(str)
    if len(sample) < 10:
        return False, None, 0.0

    best_delimiter, best_share = None, 0.0
    for delimiter in delimiters:
        share = float(sample.str.contains(delimiter, regex=False).mean())
        if share > best_share:
            best_delimiter, best_share = delimiter, share
    if best_delimiter is None or best_share < DETECTION.multiselect_ratio:
        return False, None, 0.0

    average = float(sample.str.split(best_delimiter).apply(len).mean())
    if average < DETECTION.multiselect_min_parts:
        return False, None, round(average, 2)
    return True, best_delimiter, round(average, 2)


def name_tokens(name):
    spaced = _CAMEL_SPLIT.sub("_", str(name))
    return re.findall(r"[a-z0-9]+", spaced.lower())


def is_identifier(name, distinct, non_null, thresholds= DETECTION):
    if non_null == 0:
        return False
    tokens = name_tokens(name)
    if not tokens:
        return False
    named_like_id = bool(set(tokens) & _ID_TOKENS) or tokens[-1] in _ID_SUFFIX_TOKENS
    return named_like_id and distinct / non_null >= thresholds.id_unique_ratio


def infer_kind(series, thresholds= DETECTION):
    if len(series) == 0 or series.isna().all():
        return ColumnKind.EMPTY
    if ptypes.is_bool_dtype(series):
        return ColumnKind.BOOLEAN
    if ptypes.is_numeric_dtype(series):
        return ColumnKind.NUMERIC
    if ptypes.is_datetime64_any_dtype(series):
        return ColumnKind.DATETIME
    if isinstance(series.dtype, pd.CategoricalDtype):
        return ColumnKind.CATEGORICAL
    if not is_text_like(series):
        return ColumnKind.TEXT

    if boolean_ratio(series) >= thresholds.boolean_ratio:
        return ColumnKind.BOOLEAN
    if numeric_ratio(series) >= thresholds.numeric_ratio:
        return ColumnKind.NUMERIC
    if datetime_ratio(series) >= thresholds.datetime_ratio:
        return ColumnKind.DATETIME

    non_null = int(series.notna().sum())
    distinct = int(clean_text(series).nunique())
    distinct_ratio = distinct / non_null if non_null else 0.0
    if distinct <= thresholds.categorical_max_unique or distinct_ratio <= thresholds.categorical_max_ratio:
        return ColumnKind.CATEGORICAL
    return ColumnKind.TEXT


def numeric_stats(series, iqr_factor= 1.5):
    values = to_numeric(series).dropna()
    if values.empty:
        return None
    q1, median, q3 = (float(values.quantile(q)) for q in (0.25, 0.5, 0.75))
    spread = q3 - q1
    lower, upper = q1 - iqr_factor * spread, q3 + iqr_factor * spread
    outliers = int(((values < lower) | (values > upper)).sum()) if spread > 0 else 0
    return NumericStats(
        count=int(values.size),
        mean=float(values.mean()),
        std=float(values.std(ddof=1)) if values.size > 1 else 0.0,
        minimum=float(values.min()),
        q1=q1,
        median=median,
        q3=q3,
        maximum=float(values.max()),
        outlier_count=outliers,
        lower_bound=lower,
        upper_bound=upper,
    )


def text_flags(series):
    flags = ColumnFlags()
    raw = series.dropna().astype("string")
    if raw.empty:
        return flags

    stripped = raw.str.strip()
    flags.padding_count = int(((raw != stripped) & (raw.str.len() > 0)).sum())
    flags.has_padding = flags.padding_count > 0

    flags.case_variant_count = max(int(stripped.nunique()) - int(stripped.str.lower().nunique()), 0)
    flags.has_case_variants = flags.case_variant_count > 0

    lowered = clean_text(series).dropna().astype(str).str.lower()
    flags.placeholder_count = int(lowered.isin(set(PLACEHOLDER_TOKENS)).sum())
    return flags


def profile_column(name, series):
    kind = infer_kind(series)
    flags = text_flags(series) if is_text_like(series) else ColumnFlags()

    non_null = int(series.notna().sum())
    missing = int(series.isna().sum())
    distinct = int(series.nunique())
    trimmed_distinct = (
        int(clean_text(series).nunique()) if is_text_like(series) else distinct
    )

    top_values: list[tuple[str, int]] = []
    if kind not in (ColumnKind.NUMERIC, ColumnKind.DATETIME, ColumnKind.EMPTY):
        counts = clean_text(series).dropna().value_counts().head(MAX_TOP_VALUES)
        top_values = [(_display(value), int(count)) for value, count in counts.items()]

    samples = [_display(value) for value in sample_values(series).head(MAX_SAMPLE_VALUES)]

    if is_text_like(series) and kind is ColumnKind.NUMERIC:
        flags.stored_as_text = True
        invalid = series.notna() & to_numeric(series).isna()
        flags.non_numeric_count = int(invalid.sum())
        flags.non_numeric_examples = [_display(value) for value in series[invalid].head(MAX_SAMPLE_VALUES)]

    if kind in (ColumnKind.CATEGORICAL, ColumnKind.TEXT):
        is_multi, delimiter, average = detect_multiselect(series)
        flags.is_multiselect = is_multi
        flags.multiselect_delimiter = delimiter
        flags.multiselect_avg_items = average

    flags.is_constant = non_null > 0 and distinct <= 1
    flags.is_likely_id = kind is not ColumnKind.EMPTY and is_identifier(name, distinct, non_null)

    return ColumnProfile(
        name=str(name),
        dtype=str(series.dtype),
        kind=kind,
        non_null=non_null,
        missing=missing,
        unique=distinct,
        unique_trimmed=trimmed_distinct if trimmed_distinct != distinct else None,
        top_values=top_values,
        sample_values=samples,
        numeric=numeric_stats(series) if kind is ColumnKind.NUMERIC else None,
        flags=flags,
    )

# --- Reading a file --------------------------------------------------------

_SAMPLE_LINES = 200


@dataclass


class LoadedDataset:

    name: str
    frame: pd.DataFrame
    sheet: str | None = None
    sheet_names: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def file_extension(filename):
    return Path(filename).suffix.lower()


def duplicate_name_notes(frame):
    renamed = []
    names = list(frame.columns)
    for name in names:
        base, _, suffix = str(name).rpartition(".")
        if suffix.isdigit() and base in names:
            renamed.append(f"'{base}' -> '{name}'")
    if not renamed:
        return []
    return [
        f"{len(renamed)} repeated column name(s) were renamed so they can be told apart: "
        + ", ".join(renamed[:4])
        + (" ..." if len(renamed) > 4 else "")
    ]


def is_excel(filename):
    return file_extension(filename) in EXCEL_EXTENSIONS


def validate_extension(filename):
    if file_extension(filename) not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(
            f"'{file_extension(filename) or 'unknown'}' files are not supported. "
            f"Upload one of: {', '.join(SUPPORTED_EXTENSIONS)}."
        )


def decode_bytes(data):
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16"), "utf-16"
    for encoding in CSV_ENCODINGS:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace"), "latin-1 (with replacements)"


def sniff_delimiter(text):
    sample = "\n".join(text.splitlines()[:_SAMPLE_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters="".join(CSV_DELIMITERS)).delimiter
    except csv.Error:
        pass
    lines = [line for line in sample.splitlines() if line.strip()]
    best, best_score = ",", 0.0
    for delimiter in CSV_DELIMITERS:
        counts = [line.count(delimiter) for line in lines]
        if not lines or max(counts) == 0:
            continue
        most_common = max(set(counts), key=counts.count)
        consistency = counts.count(most_common) / len(counts)
        score = consistency * most_common
        if score > best_score:
            best, best_score = delimiter, score
    return best


def read_csv_bytes(data, filename, has_header=True):
    text, encoding = decode_bytes(data)
    delimiter = sniff_delimiter(text)
    try:
        frame = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            header=0 if has_header else None,
            skip_blank_lines=True,
            low_memory=False,
        )
    except Exception as error:
        raise DataLoadError(
            f"Could not parse '{filename}' as a table: {error}. "
            "If the file uses an unusual layout, try re-saving it as CSV UTF-8 from Excel."
        ) from error

    if not has_header:
        frame.columns = [f"Column {index + 1}" for index in range(frame.shape[1])]

    notes = [
        f"Read as CSV: {encoding} encoding, '{delimiter}' separator"
        + ("" if has_header else ", no header row"),
    ]
    notes.extend(duplicate_name_notes(frame))
    return LoadedDataset(name=filename, frame=frame, notes=notes)


def list_sheets(data, filename):
    try:
        with pd.ExcelFile(io.BytesIO(data)) as workbook:
            return list(workbook.sheet_names)
    except ImportError as error:
        raise DataLoadError(
            "Reading this Excel format needs an extra package. "
            "Install it with: pip install openpyxl xlrd"
        ) from error
    except Exception as error:
        raise DataLoadError(f"Could not open '{filename}' as an Excel workbook: {error}") from error


def read_excel_bytes(data, filename, sheet=None):
    sheets = list_sheets(data, filename)
    chosen = sheet or sheets[0]
    if chosen not in sheets:
        raise DataLoadError(
            f"Sheet '{chosen}' is not in this workbook. Available sheets: {', '.join(sheets)}."
        )
    try:
        frame = pd.read_excel(io.BytesIO(data), sheet_name=chosen)
    except Exception as error:
        raise DataLoadError(f"Could not read sheet '{chosen}': {error}") from error

    repeated = list(frame.columns[frame.columns.duplicated()])
    if repeated:
        seen: dict[str, int] = {}
        renamed = []
        for position, name in enumerate(frame.columns):
            if name in seen:
                seen[name] += 1
                new_name = f"{name} ({seen[name]})"
                while new_name in frame.columns:
                    seen[name] += 1
                    new_name = f"{name} ({seen[name]})"
                frame.columns.values[position] = new_name
                renamed.append(f"'{name}' -> '{new_name}'")
            else:
                seen[name] = 1
        frame = frame.copy()

    notes = [f"Read sheet '{chosen}' of {len(sheets)} in the workbook"]
    if len(sheets) > 1:
        notes.append("Other sheets: " + ", ".join(name for name in sheets if name != chosen))
    if repeated:
        notes.append(
            f"{len(repeated)} repeated column name(s) were renamed so they can be told apart: "
            + ", ".join(renamed[:4])
        )
    return LoadedDataset(name=filename, frame=frame, sheet=chosen, sheet_names=sheets, notes=notes)


def check_frame(frame, filename):
    if frame.shape[1] == 0:
        raise EmptyDataError(
            f"'{filename}' has no columns. Check that the first row holds the column names."
        )
    if frame.shape[0] == 0:
        raise EmptyDataError(
            f"'{filename}' has column names but no rows. Upload a file that contains data."
        )


def read_file(
    data,
    filename,
    sheet=None,
    has_header=True,
):
    if not data:
        raise DataLoadError("The uploaded file is empty.")
    validate_extension(filename)
    loaded = (
        read_excel_bytes(data, filename, sheet)
        if is_excel(filename)
        else read_csv_bytes(data, filename, has_header)
    )
    loaded.frame.columns = [str(column).strip() for column in loaded.frame.columns]
    check_frame(loaded.frame, filename)
    loaded.notes.append(f"{loaded.frame.shape[0]:,} rows x {loaded.frame.shape[1]} columns")
    duplicated_names = loaded.frame.columns[loaded.frame.columns.duplicated()].tolist()
    if duplicated_names:
        loaded.notes.append(
            "Duplicate column names were renamed by pandas: " + ", ".join(sorted(set(duplicated_names)))
        )
    return loaded

# --- The working dataset, its history and undo -----------------------------

@dataclass(frozen=True)
class LogEntry:

    at: str
    title: str
    detail: str
    rows_before: int
    cols_before: int
    rows_after: int
    cols_after: int

    @property
    def summary(self):
        return (
            f"{self.title}: {self.rows_before:,}x{self.cols_before} "
            f"-> {self.rows_after:,}x{self.cols_after}"
        )


def _new_pipeline():
    """A fresh, empty preprocessing recipe."""
    from preprocessing import Pipeline

    return Pipeline()


@dataclass
class DatasetState:

    key: str
    name: str
    original: pd.DataFrame
    current: pd.DataFrame
    sheet: str | None = None
    notes: list[str] = field(default_factory=list)
    log: list[LogEntry] = field(default_factory=list)
    snapshots: list[pd.DataFrame] = field(default_factory=list)
    version: int = 0
    last_effect: dict[str, object] | None = None
    preprocessing: Pipeline = field(default_factory=_new_pipeline)
    _profile: DatasetProfile | None = None
    _profile_version: int = -1
    _opened_profile: DatasetProfile | None = None

    def profile(self):
        from dashboard import profile_dataset

        if self._profile is None or self._profile_version != self.version:
            self._profile = profile_dataset(self.current, name=self.name)
            self._profile_version = self.version
        return self._profile

    def opened_profile(self):
        from dashboard import profile_dataset

        if self._opened_profile is None:
            self._opened_profile = profile_dataset(self.original, name=self.name)
        return self._opened_profile

    @property
    def rows(self):
        return int(self.current.shape[0])

    @property
    def columns(self):
        return int(self.current.shape[1])

    @property
    def is_modified(self):
        return bool(self.log)

    def apply(
        self,
        frame,
        title,
        detail= "",
        effect= None,
    ):
        self.snapshots.append(self.current.copy())
        self.log.append(
            LogEntry(
                at=datetime.now().strftime("%Y-%m-%d %H:%M"),
                title=title,
                detail=detail,
                rows_before=self.rows,
                cols_before=self.columns,
                rows_after=int(frame.shape[0]),
                cols_after=int(frame.shape[1]),
            )
        )
        self.current = frame
        self.last_effect = effect
        self.version += 1

    def undo(self):
        if not self.snapshots:
            return False
        self.current = self.snapshots.pop()
        if self.log:
            self.log.pop()
        self.version += 1
        return True

    def reset(self):
        self.current = self.original.copy()
        self.log.clear()
        self.snapshots.clear()
        self.version += 1

    def prepared(self):
        return self.preprocessing.build(self.current, self.profile())


class DatasetLibrary:

    def __init__(self):
        self.datasets: dict[str, DatasetState] = {}
        self.active_key: str | None = None

    def add(self, loaded):
        key = self._unique_key(loaded.name)
        state = DatasetState(
            key=key,
            name=loaded.name,
            sheet=loaded.sheet,
            original=loaded.frame,
            current=loaded.frame.copy(),
            notes=list(loaded.notes),
        )
        self.datasets[key] = state
        self.active_key = key
        return state

    def _unique_key(self, name):
        key, suffix = name, 2
        while key in self.datasets:
            key = f"{name} ({suffix})"
            suffix += 1
        return key

    def get(self, key):
        return self.datasets.get(key) if key else None

    @property
    def active(self):
        return self.get(self.active_key)

    def remove(self, key):
        self.datasets.pop(key, None)
        if self.active_key == key:
            self.active_key = next(iter(self.datasets), None)

    def __len__(self):
        return len(self.datasets)

    @property
    def keys(self):
        return list(self.datasets)

# Display helpers: the text a table cell shows for a number or a frame.


def human_int(value):
    return f"{int(value):,}"


def human_bytes(size):
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} GB"


def human_pct(value, digits= 1):
    return f"{value:.{digits}f}%"


def display_frame(frame, keep_numeric_types= False):
    view = frame.copy()
    for name in view.columns:
        column = view[name]
        if not column.isna().any():
            continue
        is_text = (
            column.dtype == object
            or isinstance(column.dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(column)
        )
        is_ordered = pd.api.types.is_numeric_dtype(column) or pd.api.types.is_datetime64_any_dtype(column)
        if is_text or (is_ordered and not keep_numeric_types):
            view[name] = column.astype("string").fillna("—")
    return view
# A section is one file now, but the screens and the tests still read it in the
# parts it used to be split into, such as `cleaning.missing.apply` or
# `builder.MAX_POINTS`. A part is a view of this file: it carries the names the
# part used to define, and a change made through it is written to the file,
# which is where the code reads it from.


class Part:

    def __init__(self, module_name, renames=None):
        module = sys.modules[module_name]
        mapping = dict(renames or {})
        object.__setattr__(self, "_module_name", module_name)
        object.__setattr__(self, "_renames", mapping)
        for name in dir(module):
            if not name.startswith("__"):
                self.__dict__[name] = getattr(module, name)
        for name, target in mapping.items():
            self.__dict__[name] = getattr(module, target)

    def __setattr__(self, name, value):
        self.__dict__[name] = value
        module = sys.modules[object.__getattribute__(self, "_module_name")]
        renames = object.__getattribute__(self, "_renames")
        setattr(module, renames.get(name, name), value)

    def __repr__(self):
        return f"<part of {object.__getattribute__(self, '_module_name')}>"
