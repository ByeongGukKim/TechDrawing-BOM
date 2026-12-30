"""Look shared by the v2 screens: .streamlit/config.toml for Streamlit, viewer/theme.css for the 3D pages."""

from html import escape
from pathlib import Path

import streamlit as st

TONES = {"통과": "ok", "검토 필요": "look", "실패": "bad"}
CSS = """<style>
.stMainBlockContainer{padding:3.9rem 1.2rem 1.5rem;max-width:none}
.stMainBlockContainer>.stVerticalBlock,.stMainBlockContainer>div>.stVerticalBlock{gap:.6rem}
[class*="st-key-fill"] .stElementContainer:has(iframe),[class*="st-key-fill"] div:has(>iframe){height:auto}
[class*="st-key-fill"] iframe{height:max(440px,calc(100vh - 122px));border:1px solid #cdd2db;border-radius:4px;display:block}
.stMain:has(.running) [class*="st-key-fill"] iframe{height:max(440px,calc(100vh - 164px))}
.stMain p,.stMain li,.stDialog p,[data-testid=stText]{word-break:keep-all;overflow-wrap:anywhere}
.tag{display:inline-block;border-radius:4px;padding:1px 8px;font-size:14px;font-weight:700;white-space:nowrap}
.tag.ok{background:#e9f5ee;color:#1d6b3f}.tag.look{background:#fff4e0;color:#965900}.tag.bad{background:#fdecee;color:#c1121f}
.running{display:flex;align-items:center;gap:14px;height:33px;padding:0 12px;border:1px solid #cdd2db;border-radius:4px;
  background:#f4f6f9;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
.running .bar{flex:0 0 200px;height:6px;background:#cdd2db;border-radius:3px;overflow:hidden}
.running .bar i{display:block;height:100%;background:#0b4f8a}
.running .msg{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis}
.plain{margin:0;padding-left:1.2em;line-height:1.6;overflow-wrap:anywhere}.plain li{margin:.25em 0}
</style>"""


def theme():
    """CSS text for the head of every page shown in a frame."""
    return (Path(__file__).parent / "viewer" / "theme.css").read_text(encoding="utf8")


def frame():
    """Tight page margins, and `st.container(key="fill...")` whose 3D frame takes the height the window has left."""
    st.html(CSS)


def verdict(text):
    """The verdict of a drawing as a small coloured label (HTML for st.html)."""
    return f'<span class="tag {TONES.get(text, "look")}">{escape(text)}</span>'


def listing(texts):
    """Texts from the AI as a list, shown exactly as written (HTML for st.html)."""
    return '<ul class="plain">' + "".join(f"<li>{escape(str(t))}</li>" for t in texts) + "</ul>"


def running(name, pct, msg, seconds):
    """One line that says how far the analysis is (HTML for st.html)."""
    pct = max(0, min(int(pct), 100))
    return (f'<div class="running" role="status"><b>분석 중</b><span class="bar"><i style="width:{pct}%"></i></span><b>{pct}%</b>'
            f'<span class="msg">{escape(msg)} · {escape(name)}</span><span>{seconds // 60}분 {seconds % 60:02d}초</span></div>')
