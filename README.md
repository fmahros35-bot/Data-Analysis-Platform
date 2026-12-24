# Data Analysis & Visualization Platform

A Streamlit web application that takes any CSV or Excel file and analyses it end to end:
profiling, cleaning, exploratory analysis, interactive charts, preprocessing and export.
Nothing about a particular dataset is built into the code. Every column list, chart
option and cleaning choice comes from the file you upload, so a dataset the app has
never seen works the same way as the one it was developed with.

Built with Streamlit, pandas, NumPy, Plotly, openpyxl and reportlab.

## Install and run

On Windows, double-click `run_app.bat` or run it from the VS Code terminal. On macOS
or Linux, run `./run_app.sh`. The script creates a local `.venv` if needed, installs or
checks every pinned package in `requirements.txt` (including reportlab for PDF reports),
then starts the app. The first run needs internet access to install the packages.

For a manual setup instead:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The browser opens on http://localhost:8501. Upload a CSV or Excel file in the sidebar,
or open the dataset that ships with the project, `prof-dataset.xlsx`. Python 3.10 or
newer is required.

## The dataset

`prof-dataset.xlsx` is the file the project was built and checked against. It holds
10,080 rows and 24 columns in a sheet called `Student Dataset`, with 42.6% of its cells
empty, 43 duplicate rows and six columns that pack several answers into one cell with
semicolons. The workbook also carries a `Data Dictionary` sheet, an `Analysis Questions`
sheet and a `Preprocessing Notes` sheet. When a workbook has more than one sheet, the
sidebar offers a sheet picker before anything is read.

## Folder layout

One file per section, flat: every file sits next to `app.py`, and the only file
that draws anything is `screens.py`.

```
app.py                 page setup, the sidebar, and the section switch; session state
screens.py             every screen: one render function per section, and the widgets they share
shared.py              reading a file, working out what each column holds, formatting, the
                       working dataset with its history and undo
dashboard.py           the dataset profile, the column-type counts, the missing-values chart
data_explorer.py       the filter conditions and the rows the column inspector shows
answers.py             the 22 analysis questions: column roles found from types and values,
                       one function per question, and the run that answers them all
cleaning.py            missing values, duplicate rows, type conversion, text hygiene, outliers
eda.py                 summary tables, frequencies, group by, correlation, relationships
visualization.py       the seven chart types and the Plotly figures they draw
preprocessing.py       the multi-select split, the five techniques, the recipe that runs them
export.py              CSV and Excel writing, the data quality checks, the analysis report
prof-dataset.xlsx      the project dataset
requirements.txt       the pinned versions of every package the app needs
run_app.bat            one double-click start for Windows
run_app.sh             the same start script for macOS and Linux
```

Only `app.py` and `screens.py` import Streamlit. Every other file is plain Python,
so every number the app shows can be computed and checked without a browser, and a
screen only ever draws what its section file returns.

## What each section does

**Dashboard.** Rows, columns, the share of empty cells and the duplicate count for the
file that is open, the column types, where the data is thinnest, and a preview of the
first, last or random rows. The type counts follow the working data; once a conversion
has changed them, the counts the file arrived with are shown underneath them.

**Data Explorer.** Its first tab answers the 22 analysis questions from the file that is
open: each question, its answer with the numbers, and the column(s) it used. No column
name is written in the code — each role (country, age, pay, satisfaction, languages used,
…) is matched at run time from the column's type and values, and the column it chose is
printed under the answer. A question the file cannot answer says which column is missing
instead of guessing. The rest of the section: the dimensions, an inventory of every
column with what the file stored it as and what the values actually are, descriptive
statistics for the numeric and categorical columns, a full inspection of any single
column (statistics, the most frequent values, quality checks, sample rows), and a filter
builder with before and after counts. The inventory only reads the values: a type is
changed in Data Cleaning's Type conversion tab, and an identifier column is inspected
with one table of its values rather than two. Filtering only decides what is shown: it
never replaces the working dataset, so cleaning, the other sections and the exports
always see every row.

**Data Cleaning.** Missing values with several strategies, duplicate rows, type
conversion, text hygiene and outliers. Every step previews what it would do, then
applies it with rows before and after, and every step can be undone. A column stored as
text but detected as numbers, categories, dates or true/false can be converted to what
the values are, so `unknown` and `22143_DUP` become missing rather than staying in a
number column. Text hygiene trims spaces, unifies capitalisation and turns placeholder
words into missing values. Near-duplicates can keep the first copy of each group or the
last, and the preview marks which row stays. Outliers are checked in two stages: a
domain rule you state for the column (it cannot be negative, it sits between two bounds)
flags impossible values as invalid, and the IQR rule then looks for statistical
outliers among the values that passed, so an impossible value cannot stretch the fences
and hide a real one. Each stage has its own count, its own treatment and a Reason column
saying why each value was flagged. The tab you are working in stays open after an
operation.

**Exploratory Data Analysis.** The numeric and categorical summaries, frequency
distributions, group by with eight aggregations, a correlation matrix with the strongest
pairs, a comparison of any two columns, and a per-answer count for columns that hold
several answers in one cell.

**Visualization.** Histogram, bar chart, pie chart, box plot, scatter plot, line chart
and correlation heatmap. The user picks the chart and the columns, and the picker only
offers columns the chosen chart can use.

**Data Preprocessing.** Two things: a column where one cell holds several answers can be
split into one yes/no column per answer, and then the matrix is built with missing data
handling, label encoding, one-hot encoding, standardisation and min-max scaling, per
column or across every numeric or categorical column. One-Hot Encoding warns when a
column has more than 30 distinct values and requires a separate confirmation before
adding all of those columns. The split takes the column, the separator (offered as the
one the app detected, and typed over with anything else), and how many of the most
frequent answers to keep; it shows how many distinct answers there are, how many columns
it will add and which answers the cut drops. Applying it replaces the column in the
working data with whole-number 0/1 columns, so every other section reads them as numbers,
and the step is recorded and undone like any other. A row that gave no answer at all
stays empty in every new column rather than reading as 0, and a row that answered something
else gets 0. The recipe is listed in the order it runs and the matrix it builds is shown
beside the working data.

**Export & Download.** The cleaned dataset as CSV or Excel (with a cleaning log sheet),
the preprocessing matrix, an analysis report as PDF and HTML, every chart as PNG or
interactive HTML, and a data quality report.

## Notes

- The interface is in English; the presentation and the discussion material are in the
  language the course is taught in.
- The suggested rule for a numeric column is inferred from its values and its own words:
  a column of years cannot pass 70, an age cannot pass 120, and a yearly pay cannot pass
  100,000,000 — which is what catches sentinels such as 999,999,999. It is only a
  suggestion: the count and examples are shown, and nothing changes until it is used.
- Outliers are checked in two stages. A domain rule you state for the column (cannot be
  negative, between two bounds) marks values that are impossible as invalid; the IQR
  rule then looks for statistical outliers among the values that survived. The rules are
  generic, so nothing about a particular column is built in, and the suggestion the app
  offers is never applied unless you pick it. No z-score test is offered: the brief asks
  for IQR.
- A column whose values are numbers written with thousands separators or Arabic-Indic
  digits is read as numbers. A column the app cannot read as numbers is left as text
  rather than silently converted.
- The app refuses an operation that does not fit a column's type, and says why, instead
  of doing something plausible and wrong.
- The IQR rule is skipped when a column's quartiles collapse onto one number (more than half
  its values identical). The fence would equal that number, so every other value would be
  called an outlier; a yes/no column, including every column a multi-select split creates,
  is therefore never flagged as one.
- Splitting a multi-select column names each new column `<column>_<answer>` (a name
  already in the data gets `_2`, `_3`), trims the answers so ` Java` and `Java` are one,
  and keeps at most 30 answers in one step. Answers past that cut are listed as dropped,
  never dropped silently.
- The tab you are working in is kept in the page address, so a step that refreshes the
  screen leaves you where you were.
