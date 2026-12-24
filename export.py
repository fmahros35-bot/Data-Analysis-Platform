"""The logic behind the Export & Download section: CSV and Excel writing, the
data quality checks, and the analysis report as HTML and PDF."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd

from eda import (
    categorical_summary_table, correlation_matrix, measurable_columns, numeric_summary_table
)
from shared import APP_TITLE, ExportError, QualityIssue, QualityReport, Severity

from shared import Part


# --- Writing CSV and Excel -------------------------------------------------

def frame_to_csv(frame, index= False):
    try:
        return frame.to_csv(index=index).encode("utf-8-sig")
    except Exception as error:
        raise ExportError(f"Could not write the CSV: {error}") from error


def frame_to_excel(frame, sheet_name= "data", index= False):
    return frames_to_excel({sheet_name: frame}, index=index)


def frames_to_excel(frames, index= False):
    buffer = io.BytesIO()
    try:
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            for name, frame in frames.items():
                frame.to_excel(writer, sheet_name=name[:31] or "sheet", index=index)
    except Exception as error:
        raise ExportError(f"Could not write the Excel file: {error}") from error
    return buffer.getvalue()


def frame_to_markdown(frame, max_rows= 25):
    head = frame.head(max_rows)
    try:
        return head.to_markdown(index=False)
    except ImportError:
        header = "| " + " | ".join(str(c) for c in head.columns) + " |"
        divider = "|" + "|".join("---" for _ in head.columns) + "|"
        rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in head.itertuples(index=False)]
        return "\n".join([header, divider, *rows])

# --- Data quality checks ---------------------------------------------------

PENALTY = {Severity.HIGH: 8, Severity.MEDIUM: 3, Severity.LOW: 1, Severity.INFO: 0}
CAP = {Severity.HIGH: 40, Severity.MEDIUM: 30, Severity.LOW: 20, Severity.INFO: 0}


def build(profile, frame):
    issues: list[QualityIssue] = []

    if profile.missing_cells:
        issues.append(
            QualityIssue(
                category="Missing values",
                severity=Severity.HIGH if profile.missing_pct > 20 else Severity.MEDIUM,
                title=f"{profile.missing_pct:.1f}% of all cells are empty",
                detail=(
                    f"{profile.missing_cells:,} of {profile.total_cells:,} cells hold no value across "
                    f"{profile.rows:,} rows and {len(profile.columns)} columns."
                ),
                affected=profile.missing_cells,
            )
        )

    for column in profile.columns:
        if column.missing_pct >= 30:
            issues.append(
                QualityIssue(
                    category="Missing values",
                    severity=Severity.MEDIUM,
                    title=f"'{column.name}' is {column.missing_pct:.0f}% empty",
                    detail=(
                        f"{column.missing:,} of {column.missing + column.non_null:,} rows have no value in "
                        f"'{column.name}'. A column this empty answers few questions."
                    ),
                    column=column.name,
                    affected=column.missing,
                )
            )

    if profile.duplicate_rows:
        issues.append(
            QualityIssue(
                category="Duplicates",
                severity=Severity.HIGH if profile.duplicate_rows > profile.rows * 0.01 else Severity.MEDIUM,
                title=f"{profile.duplicate_rows:,} duplicate rows",
                detail=(
                    f"{profile.duplicate_rows:,} rows repeat a row above them exactly. They inflate every "
                    "count and every average."
                ),
                affected=profile.duplicate_rows,
            )
        )

    padded = [column for column in profile.columns if column.flags.has_padding]
    if padded:
        issues.append(
            QualityIssue(
                category="Text hygiene",
                severity=Severity.LOW,
                title=f"{len(padded)} column(s) carry leading or trailing spaces",
                detail=", ".join(f"'{column.name}' ({column.flags.padding_count:,})" for column in padded[:5])
                + (" ..." if len(padded) > 5 else ""),
                affected=sum(column.flags.padding_count for column in padded),
            )
        )

    case = [column for column in profile.columns if column.flags.has_case_variants]
    if case:
        issues.append(
            QualityIssue(
                category="Text hygiene",
                severity=Severity.LOW,
                title=f"{len(case)} column(s) spell the same value in different cases",
                detail=", ".join(f"'{column.name}'" for column in case[:5]) + (" ..." if len(case) > 5 else ""),
                affected=sum(column.flags.case_variant_count for column in case),
            )
        )

    placeholders = [column for column in profile.columns if column.flags.placeholder_count]
    if placeholders:
        issues.append(
            QualityIssue(
                category="Placeholders",
                severity=Severity.MEDIUM,
                title=f"{sum(column.flags.placeholder_count for column in placeholders):,} placeholder values",
                detail=(
                    "Cells that say 'unknown', 'n/a' or similar instead of being empty: "
                    + ", ".join(f"'{column.name}' ({column.flags.placeholder_count:,})" for column in placeholders[:5])
                ),
                affected=sum(column.flags.placeholder_count for column in placeholders),
            )
        )

    outliers = [
        column for column in profile.columns
        if column.numeric is not None and column.numeric.outlier_count and not column.flags.is_likely_id
    ]
    if outliers:
        issues.append(
            QualityIssue(
                category="Outliers",
                severity=Severity.MEDIUM,
                title=f"{sum(column.numeric.outlier_count for column in outliers):,} values outside the IQR fences",
                detail=(
                    "Found with the 1.5 x IQR rule: "
                    + ", ".join(f"'{column.name}' ({column.numeric.outlier_count:,})" for column in outliers[:5])
                ),
                affected=sum(column.numeric.outlier_count for column in outliers),
            )
        )

    constants = [column for column in profile.columns if column.flags.is_constant]
    if constants:
        issues.append(
            QualityIssue(
                category="Constant columns",
                severity=Severity.LOW,
                title=f"{len(constants)} column(s) hold one value everywhere",
                detail=", ".join(f"'{column.name}'" for column in constants[:5]),
                affected=len(constants),
            )
        )

    text_stored = [column for column in profile.columns if column.flags.stored_as_text]
    if text_stored:
        issues.append(
            QualityIssue(
                category="Types",
                severity=Severity.MEDIUM,
                title=f"{len(text_stored)} numeric column(s) are stored as text",
                detail=(
                    "Numbers kept as text cannot be averaged until they are converted: "
                    + ", ".join(f"'{column.name}'" for column in text_stored[:5])
                ),
                affected=len(text_stored),
            )
        )

    ids = [column for column in profile.columns if column.flags.is_likely_id]
    if ids:
        issues.append(
            QualityIssue(
                category="Identifiers",
                severity=Severity.INFO,
                title=f"{len(ids)} identifier column(s)",
                detail=", ".join(f"'{column.name}'" for column in ids[:5])
                + ". Kept out of statistics, encoding and scaling.",
                affected=len(ids),
            )
        )

    return QualityReport(issues=issues, score=_score(issues), grade="")


def _score(issues):
    score = 100.0
    for severity in (Severity.HIGH, Severity.MEDIUM, Severity.LOW):
        hits = [issue for issue in issues if issue.severity is severity]
        score -= min(len(hits) * PENALTY[severity], CAP[severity])
    return max(0, int(round(score)))


def grade(score):
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "E"


def with_grade(report):
    report.grade = grade(report.score)
    return report


def metrics(profile, frame):
    return {
        "Rows": profile.rows,
        "Columns": len(profile.columns),
        "Empty cells": profile.missing_cells,
        "Empty %": round(profile.missing_pct, 1),
        "Duplicate rows": profile.duplicate_rows,
        "Placeholder cells": sum(column.flags.placeholder_count for column in profile.columns),
        "Outlier values": sum(
            column.numeric.outlier_count or 0
            for column in profile.columns
            if column.numeric is not None and not column.flags.is_likely_id
        ),
        "Constant columns": sum(1 for column in profile.columns if column.flags.is_constant),
        "Numeric stored as text": sum(1 for column in profile.columns if column.flags.stored_as_text),
    }


def comparison(before, after, frame):
    first = metrics(before, frame)
    second = metrics(after, frame)
    def show(value):
        if isinstance(value, float):
            return f"{value:,.1f}"
        if isinstance(value, int):
            return f"{value:,}"
        return str(value)

    return pd.DataFrame(
        {
            "Measure": list(first),
            "Before cleaning": [show(value) for value in first.values()],
            "Now": [show(value) for value in second.values()],
        }
    )

# --- The analysis report ---------------------------------------------------

MAX_TABLE_ROWS = 40


@dataclass


class Section:

    title: str
    paragraphs: list[str] = field(default_factory=list)
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)


def _top_answer_text(column, frame):
    from eda import top_answer

    value, count, _ = top_answer(column, frame)
    return f"{value} ({count:,})" if value else ""


def build_sections(
    name,
    profile,
    frame,
    log,
    quality,
    comparison,
    recipe,
    charts,
):
    sections: list[Section] = []

    sections.append(
        Section(
            "Dataset",
            [
                f"File: {name}",
                f"{profile.rows:,} rows and {len(profile.columns)} columns, "
                f"{profile.total_cells:,} cells in total.",
                f"{profile.missing_pct:.1f}% of the cells are empty and {profile.duplicate_rows:,} rows "
                "repeat an earlier row.",
            ],
        )
    )

    columns = pd.DataFrame(
        {
            "Column": [column.name for column in profile.columns],
            "Type": [column.kind.label for column in profile.columns],
            "Filled": [column.non_null for column in profile.columns],
            "Missing": [column.missing for column in profile.columns],
            "Missing %": [round(column.missing_pct, 1) for column in profile.columns],
            "Distinct": [column.distinct_cell for column in profile.columns],
            "Most frequent": [_top_answer_text(column, frame) for column in profile.columns],
        }
    )
    sections.append(Section("Columns", [], [("Every column, as detected", columns)]))

    numeric = numeric_summary_table(profile, frame)
    if not numeric.empty:
        sections.append(Section("Numeric summary", ["Mean, median, spread and the IQR fences per numeric column."], [("Numeric columns", numeric)]))

    categorical = categorical_summary_table(profile)
    if not categorical.empty:
        sections.append(Section("Categorical summary", ["Distinct values and the most common value per categorical column."], [("Categorical columns", categorical)]))

    numeric_names = measurable_columns(profile)
    if len(numeric_names) >= 2:
        matrix = correlation_matrix(frame, numeric_names).round(3).reset_index()
        matrix = matrix.rename(columns={"index": ""})
        sections.append(
            Section(
                "Correlation",
                ["Pearson correlation between the numeric columns that are not identifiers."],
                [("Correlation matrix", matrix)],
            )
        )

    if log:
        history = pd.DataFrame(
            {
                "Step": [entry.title for entry in log],
                "Detail": [entry.detail for entry in log],
                "Rows": [f"{entry.rows_before:,} -> {entry.rows_after:,}" for entry in log],
                "Columns": [f"{entry.cols_before} -> {entry.cols_after}" for entry in log],
                "When": [entry.at for entry in log],
            }
        )
        sections.append(Section("Cleaning history", [f"{len(log)} step(s) applied, in this order."], [("Steps", history)]))
    else:
        sections.append(Section("Cleaning history", ["No cleaning steps were applied to this dataset."]))

    sections.append(
        Section(
            "Data quality",
            [
                f"Quality score {quality.score}/100 (grade {quality.grade}).",
                f"{len(quality.issues)} finding(s): "
                + ", ".join(f"{count} {severity}" for severity, count in quality.counts.items()),
            ],
            [("Before cleaning and now", comparison)],
        )
    )
    if quality.issues:
        findings = pd.DataFrame(
            {
                "Severity": [issue.severity.value for issue in quality.issues],
                "Category": [issue.category for issue in quality.issues],
                "Finding": [issue.title for issue in quality.issues],
                "Detail": [issue.detail for issue in quality.issues],
            }
        )
        sections.append(Section("Quality findings", [], [("What is still worth fixing", findings)]))

    if recipe:
        sections.append(Section("Preprocessing recipe", recipe))
    else:
        sections.append(Section("Preprocessing", ["No preprocessing steps were applied."]))

    if charts:
        sections.append(Section("Charts", ["Generated in the Visualization section of the app:"], [("Charts", pd.DataFrame({"Chart": charts}))]))

    return sections


def to_html(title, sections):
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{escape(title)}</title>",
        "<style>",
        "body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:2.5rem auto;max-width:960px;"
        "color:#1d2733;line-height:1.5;padding:0 1rem}",
        "h1{font-size:1.6rem;margin-bottom:.2rem}h2{font-size:1.15rem;margin-top:2rem;"
        "border-bottom:1px solid #d8dee6;padding-bottom:.3rem}",
        "table{border-collapse:collapse;width:100%;font-size:.85rem;margin:.6rem 0 1rem}",
        "th,td{border:1px solid #d8dee6;padding:.35rem .5rem;text-align:left;vertical-align:top}",
        "th{background:#f3f6f9}p{margin:.4rem 0}.note{color:#5b6773;font-size:.85rem}",
        "</style></head><body>",
        f"<h1>{escape(title)}</h1>",
        f"<p class='note'>Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · {escape(APP_TITLE)}</p>",
    ]
    for section in sections:
        parts.append(f"<h2>{escape(section.title)}</h2>")
        for paragraph in section.paragraphs:
            parts.append(f"<p>{escape(paragraph)}</p>")
        for caption, table in section.tables:
            parts.append(f"<p class='note'>{escape(caption)}</p>")
            head = table.head(MAX_TABLE_ROWS)
            parts.append(head.to_html(index=False, escape=True, border=0, classes="data"))
            if len(table) > len(head):
                parts.append(f"<p class='note'>Showing {len(head)} of {len(table)} rows.</p>")
    parts.append("</body></html>")
    return "\n".join(parts).encode("utf-8")


def to_pdf(title, sections):
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        from reportlab.lib.styles import ParagraphStyle
    except ImportError as error:
        raise ExportError("PDF export needs reportlab: pip install reportlab") from error

    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle("cell", parent=styles["BodyText"], fontSize=6.5, leading=8)
    story = [
        Paragraph(escape(title), styles["Title"]),
        Paragraph(
            f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · {escape(APP_TITLE)}",
            styles["Italic"],
        ),
        Spacer(1, 6 * mm),
    ]

    for section in sections:
        story.append(Paragraph(escape(section.title), styles["Heading2"]))
        for paragraph in section.paragraphs:
            story.append(Paragraph(escape(paragraph), styles["BodyText"]))
        for caption, table in section.tables:
            head = table.head(MAX_TABLE_ROWS)
            data = [[Paragraph(escape(str(column)), cell_style) for column in head.columns]]
            for row in head.itertuples(index=False):
                data.append([Paragraph(escape(_short(value, 90)), cell_style) for value in row])
            widths = _widths(len(head.columns), A4[0] - 30 * mm)
            pdf_table = Table(data, colWidths=widths, repeatRows=1)
            pdf_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f6")),
                        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9d2dc")),
                        ("FONTSIZE", (0, 0), (-1, -1), 7),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            story.append(Paragraph(escape(caption), styles["Italic"]))
            story.append(pdf_table)
            if len(table) > len(head):
                story.append(Paragraph(f"Showing {len(head)} of {len(table)} rows.", styles["Italic"]))
        story.append(Spacer(1, 5 * mm))

    buffer = io.BytesIO()
    try:
        document = SimpleDocTemplate(
            buffer, pagesize=A4, title=title, leftMargin=15 * mm, rightMargin=15 * mm,
            topMargin=15 * mm, bottomMargin=15 * mm,
        )
        document.build(story)
    except Exception as error:
        raise ExportError(f"Could not build the PDF: {error}") from error
    return buffer.getvalue()


def _short(value, limit=60):
    text = "" if value is None else str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _widths(count, available):
    if count <= 1:
        return [available]
    first = available * (0.30 if count > 3 else 0.4)
    rest = (available - first) / (count - 1)
    return [first] + [rest] * (count - 1)




def stem(state):
    return Path(state.name).stem or "dataset"


def cleaning_log(state):
    return pd.DataFrame(
        {
            "Step": [entry.title for entry in state.log],
            "Detail": [entry.detail for entry in state.log],
            "Rows": [f"{entry.rows_before:,} -> {entry.rows_after:,}" for entry in state.log],
            "Columns": [f"{entry.cols_before} -> {entry.cols_after}" for entry in state.log],
            "When": [entry.at for entry in state.log],
        }
    )


checks = Part(__name__)


report = Part(__name__)
