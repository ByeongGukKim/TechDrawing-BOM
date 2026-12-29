"""v2 screen: the analysis page and the parts library page.  streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="도면 → 3D·BOM v2", layout="wide")
st.navigation([
    st.Page("page_analyse.py", title="도면 분석", icon="📐", default=True),
    st.Page("page_parts.py", title="부품 목록", icon="🧩", url_path="parts"),
]).run()
