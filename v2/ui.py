"""Look shared by the v2 screens: .streamlit/config.toml for Streamlit, viewer/theme.css for the 3D pages."""

from html import escape
from pathlib import Path

import streamlit as st

import library

NAME = "TechDrawing BOM"  # shown beside the logo and on the browser tab
LOGO = str(Path(__file__).parent / "static" / "logo.svg")
TONES = {"통과": "ok", "검토 필요": "look", "실패": "bad"}
CSS = """<style>
.stApp{background:#f3f5f9}
[data-testid=stHeader]{background:#fff;border-bottom:1px solid #e8ebf1}
.stMainBlockContainer{padding:4.3rem 1.2rem 1.5rem;max-width:none}
.stMainBlockContainer>.stVerticalBlock,.stMainBlockContainer>div>.stVerticalBlock{gap:.65rem}
[class*="st-key-fill"] .stElementContainer:has(iframe),[class*="st-key-fill"] div:has(>iframe){height:auto}
[class*="st-key-fill"] iframe{height:max(440px,calc(100vh - 128px));border:0;display:block}
.stMain:has(.running) [class*="st-key-fill"] iframe{height:max(440px,calc(100vh - 176px))}
.stMain p,.stMain li,.stDialog p,[data-testid=stText]{word-break:keep-all;overflow-wrap:anywhere}
[data-testid=stHeaderLogo]{width:30px;height:30px;max-width:none;margin:0}
[data-testid=stHeaderLogoContainer]{display:flex;align-items:center;gap:10px;max-width:none;flex:none;padding:0 22px 0 4px;margin-right:14px;border-right:1px solid #e8ebf1;white-space:nowrap}
[data-testid=stHeaderLogoContainer]>div{flex:none}[data-testid=stHeaderLogoContainer]::after{content:"@NAME@";font-size:17px;font-weight:700;letter-spacing:-.02em;color:#1b2130}
.stElementContainer:has(.totals){position:absolute}
.totals{position:fixed;top:0;right:1.3rem;height:55px;z-index:999991;display:flex;align-items:center;gap:18px;color:#667085;font-size:14px}.totals b{color:#1b2130;font-weight:650}
[data-testid=stTopNavLink]{padding:5px 12px}[data-testid=stTopNavLink][aria-current=page]{background:#e8f1fe}[data-testid=stTopNavLink][aria-current=page] :is(p,span){color:#1668dc}
.stMain :is(.stSelectbox,.stMultiSelect,.stTextInput) :is([role=group],[data-testid=stTextInputRootElement]){background:#fff}
.stDataFrame{border-radius:12px;box-shadow:0 0 0 1px #1b21300d,0 3px 10px #1b21300d}
.stMain .stExpander details{background:#fff;border-color:#e8ebf1;border-radius:12px;overflow:hidden}
.tag{display:inline-block;border-radius:99px;padding:2px 11px;font-size:13px;font-weight:650;white-space:nowrap}
.tag.ok{background:#e6f6ed;color:#1a7544}.tag.look{background:#fff3dc;color:#9a5b00}.tag.bad{background:#fdeced;color:#c8232c}
.running{display:flex;align-items:center;gap:14px;height:38px;padding:0 16px;border-radius:12px;box-shadow:0 0 0 1px #1b21300d,0 3px 10px #1b21300d;
  background:#fff;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
.running .bar{flex:0 0 200px;height:6px;background:#e8ebf1;border-radius:3px;overflow:hidden}
.running .bar i{display:block;height:100%;background:#1668dc;border-radius:3px}
.running .msg{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;color:#667085}
.plain{margin:0;padding-left:1.2em;line-height:1.6;overflow-wrap:anywhere}.plain li{margin:.25em 0}
</style>""".replace("@NAME@", NAME)


def theme():
    """CSS text for the head of every page shown in a frame."""
    return (Path(__file__).parent / "viewer" / "theme.css").read_text(encoding="utf8")


def frame():
    """Tight page margins, and `st.container(key="fill...")` whose 3D frame takes the height the window has left."""
    st.html(CSS)


def totals():
    """What the library holds, at the right end of the page head."""
    drawings, parts = library.size()
    if drawings:
        st.html(f'<div class="totals"><span>등록 도면 <b>{drawings}장</b></span><span>부품 <b>{parts}종</b></span></div>')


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
