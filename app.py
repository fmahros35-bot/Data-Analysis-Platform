"""Navigation and session state for the app.

The page is set up here, the sidebar opens files and switches sections, and the
chosen section is handed to its screen in screens.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

import screens
from shared import (
    APP_ICON,
    APP_TAGLINE,
    APP_TITLE,
    DAPError,
    DatasetLibrary,
    MAX_UPLOAD_MB,
    SUPPORTED_EXTENSIONS,
    is_excel,
    list_sheets,
    read_file,
)

SECTIONS = {
    "Dashboard": screens.render_dashboard,
    "Data Explorer": screens.render_data_explorer,
    "Data Cleaning": screens.render_cleaning,
    "Exploratory Data Analysis": screens.render_eda,
    "Visualization": screens.render_visualization,
    "Data Preprocessing": screens.render_preprocessing,
    "Export & Download": screens.render_export,
}

# The session-state keys keep the names they were given before the restructure,
# so a browser that is already open keeps the datasets it has loaded.
_LIBRARY = "dap.library"
_LOADED_FINGERPRINT = "dap.loaded_fingerprint"
_LOADED_KEY = "dap.loaded_key"


def library():
    if _LIBRARY not in st.session_state:
        st.session_state[_LIBRARY] = DatasetLibrary()
    return st.session_state[_LIBRARY]


def active():
    return library().active


def already_loaded(fingerprint):
    return st.session_state.get(_LOADED_FINGERPRINT) == fingerprint


def remember_upload(fingerprint, key):
    st.session_state[_LOADED_FINGERPRINT] = fingerprint
    st.session_state[_LOADED_KEY] = key


def open_file(data, filename, sheet=None, has_header=True):
    loaded = read_file(data, filename, sheet=sheet, has_header=has_header)
    previous = st.session_state.get(_LOADED_KEY)
    if previous and previous in library().datasets and library().datasets[previous].name == filename:
        library().remove(previous)
    state = library().add(loaded)
    st.session_state["sidebar.dataset"] = state.key
    return state


def bootstrap_from_environment():
    path = os.environ.get("DAP_AUTOLOAD")
    if not path or len(library()):
        return
    file_path = Path(path)
    if not file_path.exists():
        return
    try:
        open_file(file_path.read_bytes(), file_path.name)
    except DAPError as error:
        st.sidebar.error(str(error))


def _styles():
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2.2rem; padding-bottom: 3rem;}
        div[data-testid="stMetricValue"] {font-size: 1.6rem;}
        div[data-testid="stMetricLabel"] {font-size: 0.85rem;}

        /* Primary text is dark; grey is kept for secondary metadata only. */
        .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li {color: #1c1a1b;}
        div[data-testid="stCaptionContainer"] p {color: #4a4547;}
        div[data-testid="stMetricLabel"] p {color: #4a4547;}
        div[data-testid="stWidgetLabel"] p {color: #1c1a1b;}

        /* Sidebar section list: a quiet list with one clear selected row. */
        section[data-testid="stSidebar"] div[role="radiogroup"] {gap: 1px;}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            padding: 7px 10px; margin: 0; border-radius: 8px; width: 100%;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {background: #eef1f0;}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background: #e6eeeb;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
            color: #14524a; font-weight: 600;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {color: #2a2728;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _welcome():
    st.subheader("Upload a dataset to begin")
    st.markdown(
        "Use the sidebar to open a **CSV** or **Excel** file. The app reads it, works out what each "
        "column holds, and fills in every screen from there. Nothing about a particular dataset is "
        "built into the code."
    )
    left, middle, right = st.columns(3)
    with left:
        st.markdown("**It works out the types itself**")
        st.caption("Numbers stored as text, categories, dates, identifiers and multi-select columns.")
    with middle:
        st.markdown("**It refuses what makes no sense**")
        st.caption("No mean of a category, no silent cast of text to numbers.")
    with right:
        st.markdown("**It tells you what is wrong**")
        st.caption("Missing values, duplicates, padded text, placeholders, outliers.")
    st.divider()
    st.markdown("**The seven sections**")
    st.markdown(" · ".join(f"`{name}`" for name in SECTIONS))


def _upload_widget():
    uploaded = st.file_uploader(
        "Upload a dataset",
        type=[extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS],
        key="upload.file",
        help=f"CSV or Excel, up to {MAX_UPLOAD_MB} MB.",
    )
    if uploaded is not None and st.session_state.get("upload.name") != uploaded.name:
        st.session_state["upload.name"] = uploaded.name
        st.session_state.pop("upload.sheet", None)
    return uploaded


def _load_if_needed(uploaded, has_header):
    data = uploaded.getvalue()
    size_mb = len(data) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        st.error(
            f"'{uploaded.name}' is {size_mb:,.0f} MB, above the {MAX_UPLOAD_MB} MB the browser can send. "
            "Split the file, or raise maxUploadSize in .streamlit/config.toml."
        )
        return
    if size_mb > 100:
        st.warning(f"Large file ({size_mb:,.0f} MB): reading it may take a few seconds.")

    sheet = None
    if is_excel(uploaded.name):
        try:
            sheets = list_sheets(data, uploaded.name)
        except DAPError as error:
            st.error(str(error))
            return
        if not sheets:
            st.error("This workbook has no sheets.")
            return
        sheet = st.selectbox("Sheet", sheets, key="upload.sheet")

    fingerprint = f"{uploaded.name}|{sheet or ''}|{has_header}|{len(data)}"
    if already_loaded(fingerprint):
        return
    try:
        state = open_file(data, uploaded.name, sheet=sheet, has_header=has_header)
    except DAPError as error:
        st.error(str(error))
        return
    remember_upload(fingerprint, state.key)


def _dataset_controls(library):
    if not len(library):
        return
    keys = library.keys
    current = library.active_key if library.active_key in keys else keys[0]
    chosen = st.selectbox("Open dataset", keys, index=keys.index(current), key="sidebar.dataset")
    library.active_key = chosen

    state = library.active
    if state is None:
        return
    profile = state.profile()
    st.caption(
        f"{state.rows:,} rows · {state.columns} columns · "
        f"{profile.missing_pct:.1f}% missing · {profile.duplicate_rows:,} duplicates"
    )
    undo_column, reset_column = st.columns(2)
    with undo_column:
        if st.button("Undo", key="sidebar.undo", disabled=not state.snapshots, help="Step back one change"):
            state.undo()
            st.rerun()
    with reset_column:
        if st.button("Reset", key="sidebar.reset", disabled=not state.is_modified, help="Back to the uploaded file"):
            state.reset()
            st.rerun()


def _sidebar(library):
    with st.sidebar:
        st.markdown(f"### {APP_ICON} {APP_TITLE}")
        st.caption(APP_TAGLINE)
        has_header = st.checkbox("First row holds the column names", value=True, key="upload.header")
        uploaded = _upload_widget()
        if uploaded is not None:
            _load_if_needed(uploaded, has_header)
        _dataset_controls(library)
        st.divider()
        st.radio("Section", list(SECTIONS), key="nav")
        st.divider()
        st.caption(
            "Every operation checks the column type before it runs. When something does not make "
            "sense for a column, the app says so instead of doing it."
        )


def main():
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=APP_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _styles()
    bootstrap_from_environment()

    opened = library()
    _sidebar(opened)

    state = opened.active
    if state is None:
        _welcome()
        return

    section = st.session_state.get("nav", "Dashboard")
    render = SECTIONS.get(section, screens.render_dashboard)
    try:
        render(state)
    except DAPError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Something went wrong in '{section}'. The dataset was not changed.")
        with st.expander("Technical details"):
            st.exception(error)


main()
