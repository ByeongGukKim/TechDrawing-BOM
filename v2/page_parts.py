"""Parts library page: every distinct part with its ID, where it is used, and the BOM of each drawing."""

import base64
import re
import sys
from html import escape
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare
import identity
import library
import model3d
import outputs
import shared3d
import ui

state = st.session_state
SURE = {"high": "높음", "medium": "보통", "low": "낮음"}
PLAIN = re.compile(r"[\\`*_{}\[\]()#+.!$:<>~|-]")  # what markdown would act on
# The panel already names the part, and one part cannot be taken apart: only the drawing area and the view buttons stay.
ALONE = """body{min-height:0;padding:0;background:#fff}header,.scene.one .slider,.scene.one .info,.scene.one #cut,.scene.one #mode{display:none}
.scene.one{border-radius:0;box-shadow:none}</style>"""
JOINS = "이미 있는 ID입니다. 저장하면 형상이 다른 부품이 한 ID로 묶입니다."
# The list and the panel beside it fill the window; each scrolls by itself.
st.html("""<style>
.head{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 18px;font-size:15px}.head h1{font-size:22px;line-height:1.3;margin:0;padding:0}
.head b{font-variant-numeric:tabular-nums}.head{color:#667085}.head h1,.head b{color:#1b2130}.head .look b{color:#9a5b00}
.st-key-rows,.st-key-panel,.st-key-sheet_rows{flex:none;height:max(300px,calc(100vh - 270px))}
.st-key-panel{height:max(400px,calc(100vh - 172px))}.st-key-panel_part,.st-key-panel_use{overflow:hidden auto;padding:14px 16px;background:#fff;border-radius:12px;box-shadow:0 0 0 1px #1b21300d,0 3px 10px #1b21300d}
.st-key-panel iframe{min-height:240px;border:1px solid #e8ebf1;border-radius:10px;display:block}
.st-key-fill_shared iframe{height:max(480px,calc(100vh - 182px))}
.st-key-rows [data-testid="stElementToolbar"]{display:none}
.part h2{font-size:20px;line-height:1.35;margin:0;padding:0;overflow-wrap:anywhere}.part h2 span{font-weight:400;font-size:16px;margin-left:8px}
.part p,.use{margin:0;line-height:1.5;font-size:14px;overflow-wrap:anywhere}.part .soft,.use.soft{color:#667085}.use.soft{font-size:13px;max-height:40px;overflow-y:auto}
.why{background:#fff3dc;border-radius:8px;padding:6px 12px;font-size:14px;line-height:1.5;max-height:76px;overflow-y:auto}.why b{color:#9a5b00}
</style>""")

if library.pending():
    with st.spinner("새 분석 결과를 등록하는 중입니다. 도면 한 장에 몇 초 걸립니다."):
        _, problems = library.sync()
    for p in problems:
        st.error("등록하지 못한 도면이 있습니다.")
        st.text(p)

entries, drawings = library.parts(), library.drawings()
if not entries:
    st.info("아직 등록된 부품이 없습니다. '도면 분석'에서 도면을 분석하면 여기에 쌓입니다.")
    st.stop()
of = {d["code"]: d for d in drawings}
owner = {s["uid"]: e for e in entries for s in e["shapes"]}


# ---------------------------------------------------------------- texts and cached pictures
def short(code):
    """BP000-123456-00 -> 123456, while that stays unique."""
    middle = code.split("-")[1] if code.count("-") == 2 else code
    return middle if sum(f"-{middle}-" in d["code"] for d in drawings) == 1 else code


def common_name(e):
    return e["names"].most_common(1)[0][0] if e["names"] else ""


def doubt(e):
    """Why a person should look at a part, in the few words a cell of the list has room for."""
    reasons = list(dict.fromkeys(r for rs in e["checks"].values() for r in rs))
    return (f"{len(reasons)}건: " if len(reasons) > 1 else "") + cut(reasons[0], 22 if len(reasons) < 2 else 18) if reasons else ""


def cut(words, length):
    return words if len(words) <= length else words[:length].rstrip() + "…"


@st.cache_data(show_spinner=False, max_entries=2000)
def image(picture):
    """The stored picture at list size, as a data URL."""
    small = cv2.resize(cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_UNCHANGED), (104, 104), interpolation=cv2.INTER_AREA)
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", small)[1].tobytes()).decode()


@st.cache_data(show_spinner="3D를 만드는 중", max_entries=60)
def viewer(uid):
    part = library.shape_part(uid)
    records = outputs.models([part], [model3d.solid(part)], identity.group([part]))
    return outputs.viewer(records, "부품 3D", "부품 1개").decode("utf8").replace("</style>", ALONE, 1)


@st.cache_data(show_spinner="도면을 여는 중", max_entries=20)
def sheet(folder, members):
    return compare.sheet(Path(folder), list(members))


@st.cache_data(show_spinner="제품 3D를 만드는 중입니다. 도면 한 장에 몇 초 걸립니다.", max_entries=30)
def product(code, run):
    return shared3d.product(code, run)


def uses(uid):
    """The BOM rows of one shape, one per drawing."""
    with library.connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM bom WHERE uid = ? ORDER BY code", (uid,))]


# ---------------------------------------------------------------- changing IDs
def rename(changes, picked=None):
    """Save {shape uid: new ID}. IDs typed in the table but not saved are dropped."""
    library.rename(changes)
    state.parts_saved = state.get("parts_saved", 0) + 1
    state.pop("parts_join", None)
    if picked:
        state.parts_picked = picked
    st.rerun()


def ask_id(uids, now, shown, button, value=""):
    """A field and a button that give exactly these shapes another ID; joining a used ID is asked first."""
    with st.form(f"id{uids}{now}", border=False):
        field, press = st.columns([1.5, 1], gap="xsmall", vertical_alignment="bottom")
        new = " ".join(field.text_input("새 ID", value, max_chars=40, placeholder="새 ID" if value else "이 형상에 붙일 새 ID", label_visibility="collapsed").split())
        pressed = press.form_submit_button(button, width="stretch")
    if not new or new == now:
        return
    used = any(e["id"] == new for e in entries)
    if pressed and not used:
        rename(dict.fromkeys(uids, new), shown)
    if pressed:
        state.parts_join = (uids, new)
    if used and state.get("parts_join") == (uids, new):
        st.html(f'<div class="why"><b>{escape(now)} → {escape(new)}</b> · {JOINS}</div>')
        if st.button("그래도 묶기", type="primary"):
            rename(dict.fromkeys(uids, new), shown)


# ---------------------------------------------------------------- list and panel
def listed(found):
    """The entries in the order of the list, and the number of that list. While the list holds the same parts, a new ID
    leaves every row where it is; when parts come or go, the number changes, so no click or edit can land on another part."""
    first = {e["shapes"][0]["uid"]: e for e in found}
    if set(first) != set(state.get("parts_rows", [])) or "parts_list" not in state:
        state.parts_rows, state.parts_list = list(first), state.get("parts_list", 0) + 1
    return [first[uid] for uid in state.parts_rows], state.parts_list


def fit(key, rows, height):
    """No empty grid lines under a short table."""
    st.html(f"<style>.st-key-{key}{{max-height:{rows * height + 36}px}}</style>")


def table(shown):
    return pd.DataFrame([{
        "형상": image(e["shapes"][0]["picture"]), "ID": e["id"], "부품명": common_name(e), "규격": e["spec"],
        "가공": cut(e["shapes"][0]["machining"], 46), "확인 필요": doubt(e), "도면 수": len(e["drawings"]),
        "총수량": e["total"], "재질": e["shapes"][0]["material"],
        "도면별 수량(1개당)": ", ".join(f"{short(c)} ×{n}" for c, n in e["drawings"].items()),
    } for e in shown], columns=["형상", "ID", "부품명", "규격", "가공", "확인 필요", "도면 수", "총수량", "재질", "도면별 수량(1개당)"])


LOOK = {"형상": st.column_config.ImageColumn(width=62), "ID": st.column_config.TextColumn(width=78, required=True, max_chars=40),
        "부품명": st.column_config.TextColumn(width=120), "규격": st.column_config.TextColumn(width=130),
        "가공": st.column_config.TextColumn(width=130), "확인 필요": st.column_config.TextColumn(width=110),
        "도면 수": st.column_config.NumberColumn("도면", width=46, help="이 부품을 쓰는 도면 수"),
        "총수량": st.column_config.NumberColumn(width=58, help="1개당 수량 × 도면의 제작 수량"),
        "재질": st.column_config.TextColumn(width=80)}


def clicked(key, uids):
    """Keep the part of the clicked cell. `uids` = the rows as they were when the list was drawn."""
    cells = state[key].selection.cells
    if cells:
        state.parts_picked = uids[cells[0][0]]


def choose(shown, number):
    """The list; a click anywhere in a row opens its part. Returns the uid of the part to show."""
    if state.get("parts_picked") not in owner and state.pop("parts_picked", None):
        st.toast("보던 부품은 도면이 다시 분석되면서 없어졌습니다.")
    picked = state.get("parts_picked", shown[0]["shapes"][0]["uid"] if shown else None)  # the first part until one is clicked
    row = next((k for k, e in enumerate(shown) if picked and e is owner[picked]), None)
    data, key = table(shown).drop(columns="도면별 수량(1개당)"), f"parts{number}"
    if row is not None:
        data = data.style.set_properties(subset=pd.IndexSlice[[row], :], **{"background-color": "#e8f1fe", "color": "#1668dc"})
    fit("rows", len(shown), 62)
    with st.container(key="rows"):
        st.dataframe(data, key=key, on_select=lambda: clicked(key, [e["shapes"][0]["uid"] for e in shown]), selection_mode="single-cell",
                     hide_index=True, height="stretch", row_height=62, column_config=LOOK, alt="부품 목록")
    return picked, row is not None


def panel(uid, visible):
    """One part: its ID and 3D, and beside it the drawing it is used in."""
    pick = owner[uid]
    left, right = st.container(key="panel_part", height="stretch", gap="xsmall"), st.container(key="panel_use", height="stretch", gap="xsmall")
    with left:
        about, by = st.empty(), {s["uid"]: s for s in pick["shapes"]}
        if len(by) > 1:
            uid = st.selectbox("형상", list(by), index=list(by).index(uid), key=f"shape{pick['id']}{uid}", label_visibility="collapsed",
                               format_func=lambda u: f"{list(by).index(u) + 1}/{len(by)} · {by[u]['spec']} · {by[u]['machining'] or '구멍 없음'}")
        shape = by[uid]
        about.html(f'<div class="part"><h2>{escape(pick["id"])}<span>{escape(shape["spec"])}</span></h2>'
                   f'<p>{escape(common_name(pick))} · {escape(shape["material"])} · 모두 {pick["total"]}개</p>'
                   f'<p><span class="soft">가공</span> {escape(shape["machining"] or "없음")}</p>'
                   + ("" if visible else '<p class="soft">지금 목록의 조건에는 맞지 않는 부품입니다.</p>') + "</div>")
        ask_id(tuple(by), pick["id"], uid, "ID 바꾸기", pick["id"])
        if len(by) > 1:
            ask_id((uid,), pick["id"], uid, "이 형상만 나누기")
        if pick["checks"]:
            st.html('<div class="why"><b>확인 필요</b> 도면의 구멍·탭 표기와 맞지 않습니다.'
                    + "".join(f"<br>{escape(short(c))}: {escape(r)}" for c, rs in pick["checks"].items() for r in rs) + "</div>")
        st.iframe(viewer(uid), height="stretch")
    with right:
        usage(uid, pick["id"])


def usage(uid, name):
    """The drawings that use one shape, and the sheet of the chosen one."""
    used = {r["code"]: r for r in uses(uid)}
    if not used:
        st.info("지금 이 형상을 쓰는 도면이 없습니다.")
        return
    first = next((c for c in state.get("parts_only", []) if c in used), next(iter(used)))
    code = st.segmented_control("쓰인 도면", list(used), default=first, required=True, key=f"use{uid}", label_visibility="collapsed",
                                format_func=lambda c: PLAIN.sub(r"\\\g<0>", f"{short(c)} ×{used[c]['quantity']}"))
    r, d = used[code], of[code]
    notes = [f"확신 {SURE.get(r['confidence'], r['confidence'])}", *([f"재질 표기 {r['noted_material']}"] if r["noted_material"] else []), *([r["note"]] if r["note"] else [])]
    line = st.container(horizontal=True, wrap=False, gap="small")
    line.html(f'<p class="use"><b>{escape(code)}</b> {escape(d["name"])} {ui.verdict(d["verdict"])}<br>{escape(r["name"])} ({escape(r["members"])})</p>')
    if line.button("3D와 비교해 보기", help="이 도면의 3D와 도면을 나란히 열고 이 부품을 켭니다."):
        st.switch_page("page_analyse.py", query_params={"code": code, "part": name})
    st.html(f'<p class="use soft">{escape(" · ".join(notes))}</p>')
    try:
        st.iframe(sheet(str(library.OUTPUT / d["run"] / code.split(" ")[-1]), tuple(r["members"].split(", "))),
                  height="stretch")
    except (OSError, ValueError, KeyError):
        st.info("이 도면의 분석 결과 폴더가 없거나 읽을 수 없습니다.")


def many(shown, number, left, right):
    """The whole list with IDs to type over, and what will change beside it."""
    with left:
        fit("rows", len(shown), 62)
    with left, st.container(key="rows"):
        # A new key drops typed values whenever the rows change, so an edit can never land on another part.
        edited = st.data_editor(table(shown), key=f"edit{number}_{state.get('parts_saved', 0)}", hide_index=True, height="stretch", row_height=62,
                                disabled=[c for c in table([]).columns if c != "ID"], column_config=LOOK)
    changes = {}
    for e, new in zip(shown, edited["ID"]):
        new = " ".join(str(new or "").split())
        if new and new != e["id"]:
            changes[e["id"]] = new
    final = [changes.get(e["id"], e["id"]) for e in entries]
    with right:
        st.html("<p class='use'>ID 칸을 누르고 새 ID를 적은 뒤 Enter를 누르면 아래 칸으로 넘어갑니다. 다 고친 뒤 한 번에 저장하세요. "
                "저장하기 전에 목록의 조건을 바꾸면 고친 내용이 지워집니다.</p>")
        if st.button(f"ID {len(changes)}개 저장" if changes else "ID 저장", type="primary", disabled=not changes):
            rename({s["uid"]: changes[e["id"]] for e in shown if e["id"] in changes for s in e["shapes"]})
        for old, new in changes.items():
            joined = final.count(new) > 1
            st.html(f'<div class="{"why" if joined else "use"}"><b>{escape(old)} → {escape(new)}</b>{" · " + JOINS if joined else ""}</div>')


# ---------------------------------------------------------------- page
head = st.container(horizontal=True, wrap=False, vertical_alignment="center")
counts = [("2장 이상에서 쓰는 부품", f"{sum(len(e['drawings']) > 1 for e in entries)}종", ""),
          ("확인 필요", f"{sum(bool(e['checks']) for e in entries)}종", "look")]
head.html('<div class="head"><h1>부품 목록</h1>' + "".join(f'<span class="{c}">{n} <b>{v}</b></span>' for n, v, c in counts) + "</div>")
head.download_button("엑셀로 받기", library.workbook, "부품목록.xlsx", on_click="ignore")

tab_parts, tab_shared, tab_bom = st.tabs(["부품별", "공용 부품 3D", "도면별 BOM"], on_change="rerun", key="parts_tab")

with tab_parts:
    bulk = state.get("parts_bulk")
    left, right = st.columns([2.6, 1] if bulk else [1, 1.12])
    with left:
        a, b = st.columns([1.2, 1])
        words = a.text_input("찾기", placeholder="ID, 부품명, 규격, 재질, 가공 (예: 26 × 40 M5)", key="parts_words", type="search", live=True,
                             label_visibility="collapsed", persist_state="session").lower().split()
        only = b.multiselect("이 도면에 쓰인 부품", list(of), key="parts_only", placeholder="이 도면에 쓰인 부품만", label_visibility="collapsed",
                             persist_state="session")
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            shared = st.toggle("2장 이상에서 쓰는 부품만", key="parts_shared", persist_state="session")
            doubtful = st.toggle("확인 필요만", key="parts_doubtful", persist_state="session",
                                 help="구멍·탭이 도면의 표기와 맞지 않아 사람이 봐야 하는 부품입니다.")
            st.toggle("ID 한꺼번에 고치기", key="parts_bulk")

    def text(e):
        return " ".join([e["id"], *e["names"], *(s[k] for s in e["shapes"] for k in ("kind", "material", "spec", "machining"))]).lower()

    shown, number = listed([e for e in entries if all(w in text(e) for w in words) and all(c in e["drawings"] for c in only)
                            and (not shared or len(e["drawings"]) > 1) and (not doubtful or e["checks"])])
    if bulk:
        many(shown, number, left, right)
    else:
        with left:
            picked, visible = choose(shown, number)
        if picked:
            with right, st.container(key="panel", horizontal=True, wrap=False, gap="small"):
                panel(picked, visible)

# The 3D of whole products takes seconds, so it is made only while its tab is open.
if tab_shared.open:
    with tab_shared:
        products, lost = [], []
        for code in shared3d.users(entries):
            try:
                products.append(product(code, of[code]["run"]))
            except (OSError, ValueError, KeyError):
                lost.append(code)
        if lost:
            st.warning("분석 결과 폴더가 없거나 읽을 수 없어 3D를 만들지 못한 도면이 있습니다.")
            st.text(", ".join(lost))
        if products:
            with st.container(key="fill_shared"):
                st.iframe(shared3d.page(products, entries, drawings), height=760)
        elif not lost:
            st.info("아직 두 장 이상의 도면이 함께 쓰는 부품이 없습니다.")

with tab_bom:
    line = st.container(horizontal=True, wrap=False, vertical_alignment="center")
    code = line.selectbox("도면", list(of), format_func=lambda c: f"{c} · {of[c]['name']}", key="parts_bom", label_visibility="collapsed",
                          persist_state="session", width=420)
    d, rows = of[code], library.bom(code)
    line.html(f'<p class="use">{ui.verdict(d["verdict"])} 부품 {len(rows)}종 · 제작 수량 {d["quantity"]} · '
              f'분석 {d["run"][:4]}-{d["run"][4:6]}-{d["run"][6:8]}</p>')
    if line.button("3D와 비교해 보기", key="bom_go"):
        st.switch_page("page_analyse.py", query_params={"code": code})
    if d["verdict"] != "통과":
        with st.expander("자동 검증을 통과하지 못했습니다. 치수를 잘못 읽은 부품은 ID도 다르게 붙을 수 있으니 먼저 검토하세요."):
            st.html(ui.listing(d["reasons"]))
    fit("sheet_rows", len(rows), 33)
    with st.container(key="sheet_rows"):
        wide = {"가공": 220, "확인 필요": 220, "비고": 300, "근거": 160}
        st.dataframe(pd.DataFrame([{**r, "확신": SURE.get(r["확신"], r["확신"])} for r in rows]), hide_index=True, height="stretch",
                     column_order=["부품 ID", "부품명", "규격", "가공", "확인 필요", "수량(1개당)", "총수량", "재질", "종류", "확신", "재질 표기",
                                   "비고", "구성 id", "근거"],
                     column_config={k: st.column_config.TextColumn(width=w) for k, w in wide.items()})
