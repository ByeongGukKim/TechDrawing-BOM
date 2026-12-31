"""v2 screen: the analysis page and the parts library page.  streamlit run app.py"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ui  # noqa: E402

st.set_page_config(page_title=ui.NAME, page_icon=ui.LOGO, layout="wide")
st.logo(ui.LOGO, size="large")
page = st.navigation([
    st.Page("page_analyse.py", title="도면 분석", icon=":material/view_in_ar:", default=True),
    st.Page("page_parts.py", title="부품 목록", icon=":material/category:", url_path="parts"),
], position="top")
ui.frame()
ui.totals()
page.run()
