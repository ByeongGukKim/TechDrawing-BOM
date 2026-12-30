"""v2 screen: the analysis page and the parts library page.  streamlit run app.py"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ui  # noqa: E402

st.set_page_config(page_title="도면 → 3D·BOM v2", layout="wide")
page = st.navigation([
    st.Page("page_analyse.py", title="도면 분석", default=True),
    st.Page("page_parts.py", title="부품 목록", url_path="parts"),
], position="top")
ui.frame()
page.run()
