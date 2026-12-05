"""MedAssist AI web UI. Run: uv run streamlit run frontend/streamlit_app.py"""

import sys
from pathlib import Path

# `streamlit run` puts only this folder on sys.path; add the repo root for `frontend.*` imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from frontend.theme import apply_theme

st.set_page_config(
    page_title="MedAssist AI",
    page_icon=":material/health_and_safety:",
    layout="wide",
)
apply_theme()

pages = [
    st.Page("views/ask.py", title="Ask", icon=":material/forum:", default=True),
    st.Page("views/library.py", title="Library", icon=":material/library_books:"),
    st.Page("views/evaluation.py", title="Evaluation", icon=":material/monitoring:"),
]
st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large")
st.navigation(pages, position="top").run()
