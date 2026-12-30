"""Parts library page: every distinct part with its ID, where it is used, and the BOM of each drawing."""

import base64
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import identity
import library
import model3d
import outputs
import shared3d

st.title("부품 목록")
st.caption("도면마다 가장 최신 분석의 BOM을 모으고, 3D 형상·치수·구멍·재질이 모두 같은 부품에 같은 ID를 붙입니다. "
           "ID는 프로그램의 제안이며 표에서 바로 바꿀 수 있습니다.")

if library.pending():
    with st.spinner("새 분석 결과를 등록하는 중입니다. 도면 한 장에 몇 초 걸립니다."):
        _, problems = library.sync()
    for p in problems:
        st.error(f"등록하지 못했습니다: {p}")

entries, drawings = library.parts(), library.drawings()
if not entries:
    st.info("아직 등록된 부품이 없습니다. '도면 분석'에서 도면을 분석하면 여기에 쌓입니다.")
    st.stop()


def short(code):
    """BP000-123456-00 -> 123456, while that stays unique."""
    middle = code.split("-")[1] if code.count("-") == 2 else code
    return middle if sum(f"-{middle}-" in d["code"] for d in drawings) == 1 else code


def image(shape):
    return "data:image/png;base64," + base64.b64encode(shape["picture"]).decode()


@st.cache_data(show_spinner="3D를 만드는 중")
def viewer(uid, title):
    part = library.shape_part(uid)
    records = outputs.models([part], [model3d.solid(part)], identity.group([part]))
    return outputs.viewer(records, title, "부품 1개").decode("utf8")


@st.cache_data(show_spinner="제품 3D를 만드는 중입니다. 도면 한 장에 몇 초 걸립니다.", max_entries=30)
def product(code, run):
    return shared3d.product(code, run)


a, b, c, d = st.columns([1, 1, 1, 1])
a.metric("도면", f"{len(drawings)}장")
b.metric("부품 ID", f"{len(entries)}종")
c.metric("2장 이상에서 쓰는 부품", f"{sum(len(e['drawings']) > 1 for e in entries)}종")
d.download_button("엑셀로 받기", library.workbook, "부품목록.xlsx", width="stretch", on_click="ignore")

tab_parts, tab_shared, tab_bom = st.tabs(["부품별", "공용 부품 3D", "도면별 BOM"], on_change="rerun", key="parts_tab")

with tab_parts:
    left, middle, right, last = st.columns([2, 2, 1.3, 1.1], vertical_alignment="bottom")
    words = left.text_input("찾기", placeholder="ID, 부품명, 규격, 재질, 가공 (예: 26 × 40 M5)").lower().split()
    only = middle.multiselect("이 도면에 쓰인 부품", [d["code"] for d in drawings])
    shared = right.toggle("2장 이상에서 쓰는 부품만")
    doubtful = last.toggle("확인 필요만", help="구멍·탭이 도면의 표기와 맞지 않아 사람이 봐야 하는 부품입니다.")

    def text(e):
        s = e["shapes"][0]
        return " ".join([e["id"], *e["names"], s["kind"], s["material"], s["spec"], s["machining"]]).lower()

    shown = [e for e in entries if all(w in text(e) for w in words) and all(c in e["drawings"] for c in only)
             and (not shared or len(e["drawings"]) > 1) and (not doubtful or e["checks"])]
    st.caption(f"{len(shown)}종 표시 · 확인 필요 {sum(bool(e['checks']) for e in shown)}종 · ID 칸을 두 번 클릭하면 바꿀 수 있습니다.")
    def doubt(e):
        reasons = list(dict.fromkeys(r for rs in e["checks"].values() for r in rs))
        return (f"{len(reasons)}건: " if len(reasons) > 1 else "") + " / ".join(reasons)

    table = pd.DataFrame([{
        "형상": image(e["shapes"][0]), "ID": e["id"], "부품명": e["names"].most_common(1)[0][0] if e["names"] else "",
        "규격": e["spec"], "가공": e["shapes"][0]["machining"], "확인 필요": doubt(e),
        "재질": e["shapes"][0]["material"],
        "도면 수": len(e["drawings"]), "도면별 수량(1개당)": ", ".join(f"{short(c)} ×{n}" for c, n in e["drawings"].items()),
        "총수량": e["total"],
    } for e in shown], columns=["형상", "ID", "부품명", "규격", "가공", "확인 필요", "재질", "도면 수", "도면별 수량(1개당)", "총수량"])
    # A new key drops typed values whenever the rows change, so an edit can never land on another part.
    key = f"parts{st.session_state.get('parts_saved', 0)}_{hash(tuple(e['id'] for e in shown))}"
    edited = st.data_editor(
        table, key=key, hide_index=True, width="stretch", height=560, row_height=64,
        disabled=[c for c in table.columns if c != "ID"],
        column_config={"형상": st.column_config.ImageColumn(width="small"),
                       "ID": st.column_config.TextColumn(required=True, max_chars=40),
                       "규격": st.column_config.TextColumn(width="medium"), "가공": st.column_config.TextColumn(width="medium"),
                       "확인 필요": st.column_config.TextColumn(width="medium", help="이유 전체는 아래 '부품 자세히 보기'에 나옵니다."),
                       "도면별 수량(1개당)": st.column_config.TextColumn(width="medium"),
                       "총수량": st.column_config.NumberColumn(help="1개당 수량 × 도면의 제작 수량")})
    changes = {}
    for e, new in zip(shown, edited["ID"]):
        new = " ".join(str(new or "").split())
        if new and new != e["id"]:
            changes[e["id"]] = new
    if changes:
        final = [changes.get(e["id"], e["id"]) for e in entries]
        for old, new in changes.items():
            joined = final.count(new) > 1
            (st.warning if joined else st.info)(
                f"{old} → **{new}**" + (" · 이미 있는 ID입니다. 저장하면 형상이 다른 부품이 한 ID로 묶입니다." if joined else ""))
        if st.button("ID 변경 저장", type="primary"):
            library.rename({s["uid"]: changes[e["id"]] for e in shown if e["id"] in changes for s in e["shapes"]})
            st.session_state.parts_saved = st.session_state.get("parts_saved", 0) + 1
            st.rerun()

    st.subheader("부품 자세히 보기")
    if shown:
        names = {e["id"]: e for e in shown}
        pick = names[st.selectbox("부품", list(names), format_func=lambda i: f"{i} · {names[i]['shapes'][0]['spec']}"
                                  + (f" · {names[i]['names'].most_common(1)[0][0]}" if names[i]["names"] else ""))]
        shape = pick["shapes"][0]
        if len(pick["shapes"]) > 1:
            st.write(f"이 ID에는 형상 {len(pick['shapes'])}개가 묶여 있습니다. 잘못 묶었다면 아래에서 새 ID를 적어 나누세요.")
            shape = st.radio("형상", pick["shapes"], horizontal=True, format_func=lambda s: f"{s['spec']} · {s['machining'] or '구멍 없음'}")
            one, two = st.columns([2, 1], vertical_alignment="bottom")
            split = one.text_input("이 형상에 붙일 새 ID", key=f"split{shape['uid']}")
            if two.button("이 형상만 나누기", disabled=not split.strip()):
                library.rename({shape["uid"]: split})
                st.session_state.parts_saved = st.session_state.get("parts_saved", 0) + 1
                st.rerun()
        view, info = st.columns([3, 2])
        with view:
            st.iframe(viewer(shape["uid"], f"{pick['id']} {shape['spec']}"), height=620)
        with info:
            st.write(f"**규격** {shape['spec']}  \n**가공** {shape['machining'] or '없음'}  \n**재질** {shape['material']}")
            if pick["checks"]:
                st.write("**확인 필요** 도면의 구멍·탭 표기와 맞지 않습니다.")
                st.text("\n".join(f"{short(c)}: {r}" for c, rs in pick["checks"].items() for r in rs))  # not markdown
            uses = [r for r in library.bom() if r["부품 ID"] == pick["id"]]
            st.dataframe(pd.DataFrame(uses, columns=["도면번호", "부품명", "수량(1개당)", "총수량", "확신", "구성 id", "확인 필요", "재질 표기", "비고"]),
                         hide_index=True, width="stretch")

# The 3D of whole products takes seconds, so it is made only while its tab is open.
if tab_shared.open:
    with tab_shared:
        st.caption("왼쪽에서 부품을 누르면 그 부품을 쓰는 제품이 모두 나오고, 붙은 자리가 빨갛게 켜집니다. "
                   "자리마다 확대한 모습과 어디에 붙었는지도 함께 보여 줍니다.")
        runs = {d["code"]: d["run"] for d in drawings}
        products, lost = [], []
        for c in shared3d.users(entries):
            try:
                products.append(product(c, runs[c]))
            except (OSError, ValueError, KeyError):
                lost.append(c)
        if lost:
            st.warning(f"분석 결과 폴더가 없거나 읽을 수 없어 3D를 만들지 못했습니다: {', '.join(lost)}")
        if products:
            st.iframe(shared3d.page(products, entries, drawings), height=860)
        elif not lost:
            st.info("아직 두 장 이상의 도면이 함께 쓰는 부품이 없습니다.")

with tab_bom:
    of = {d["code"]: d for d in drawings}
    code = st.selectbox("도면", list(of), format_func=lambda c: f"{c} · {of[c]['name']} · {of[c]['verdict']}")
    drawing = of[code]
    if drawing["verdict"] != "통과":
        st.warning("자동 검증을 통과하지 못한 도면입니다. 치수를 잘못 읽은 부품은 ID도 다르게 붙을 수 있으니 먼저 검토하세요.  \n"
                   + " / ".join(drawing["reasons"][:4]))
    st.caption(f"제작 수량 {drawing['quantity']} · 분석 {drawing['run'][:15]}")
    st.dataframe(pd.DataFrame(library.bom(code)).drop(columns="도면번호"), hide_index=True, width="stretch", height=600)
