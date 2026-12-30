"""Analysis page: the 3D of a drawing beside its sheet, and new analyses."""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import compare  # noqa: E402
import library  # noqa: E402
import ui  # noqa: E402

UPLOADS = HERE / "input" / "uploads"
LOGS = library.OUTPUT / "logs"
PROVIDERS = {"claude": "Claude CLI", "codex": "Codex CLI"}
EFFORTS = {"": "기본 (정확)", "medium": "보통 (빠름)", "low": "낮음 (가장 빠름)"}
state = st.session_state


# ---------------------------------------------------------------- the running analysis
@st.cache_resource
def board():
    """The latest analysis started from any browser tab: only one may run at a time."""
    return {"job": None}


def running():
    job = board()["job"]
    return job if job and job["proc"].poll() is None else None


def launch(pdf, hint, only=None):
    """Start the analysis in its own process, unless one is running."""
    if running():
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{datetime.now():%Y%m%d_%H%M%S}_{pdf.stem[:30]}.log"
    s = state.settings
    cmd = [sys.executable, "-X", "utf8", "-u", str(HERE / "pipeline.py"), str(pdf), "--provider", s["provider"],
           "--rounds", str(s["rounds"]), "--hint", hint]
    cmd += ["--effort", s["effort"]] if s["effort"] and s["provider"] == "claude" else []
    cmd += ["--only", only] if only else []
    with log.open("wb") as out:
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=out, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    board()["job"] = {"proc": proc, "log": log, "name": library.RUN.sub("", pdf.name), "started": time.time()}
    state.watch, state.failed = log, None


def read_log(log):
    """(percent, message, result folder, all lines) of a log that may still be growing."""
    pct, msg, root = 0, "시작하는 중", None
    lines = log.read_text(encoding="utf8", errors="replace").splitlines()
    for line in lines:
        if line.startswith("PROGRESS "):
            try:
                event = json.loads(line[9:])
            except ValueError:
                continue  # half written
            pct, msg = event["pct"], event["msg"]
        elif line.startswith("OUTPUT:"):
            root = Path(line[7:].strip())
    return pct, msg, root, lines


def strip():
    """The progress line. It refreshes alone; the whole page runs again only when the analysis has ended."""
    job = running()
    if not job:
        st.rerun()
    pct, msg, _, _ = read_log(job["log"])
    st.html(ui.running(job["name"], pct, msg, int(time.time() - job["started"])))


def settle(found):
    """When the analysis this tab was watching has ended: open its result, or keep why it failed."""
    job = board()["job"]
    if not job or job["proc"].poll() is None:
        state.watch = job and job["log"]
        return
    if state.get("watch") != job["log"]:
        return
    state.watch, state.synced = None, False
    _, _, root, lines = read_log(job["log"])
    new = next(((key, r) for key, rows in found.items() for r in rows if root and r["run"] == root.name), None)
    if job["proc"].returncode == 0 and new:
        show(new[0], new[1]["run"])
        st.toast("분석이 끝났습니다.")
    else:
        lines = [s for s in lines if s.strip() and not s.startswith("PROGRESS ")]
        state.failed = {"name": job["name"], "code": job["proc"].returncode, "log": str(job["log"]), "lines": lines[-15:]}


def failure():
    """Why the last analysis failed, until it is closed."""
    f = state.failed
    with st.container(border=True, gap="small"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.html(ui.verdict("실패"), width="content")
            st.markdown(f"**분석이 실패했습니다** (종료 코드 {f['code']})", width="content")
            st.space("stretch")
            if st.button("닫기", key="close_failure"):
                state.failed = None
                st.rerun()
        st.text(f"{f['name']}\n{f['lines'][-1] if f['lines'] else '기록된 내용이 없습니다.'}")
        if len(f["lines"]) > 1:
            st.code("\n".join(f["lines"]), language=None, height="content" if len(f["lines"]) < 7 else 160)
        st.caption("전체 기록 파일")
        st.text(f["log"])


# ---------------------------------------------------------------- a new analysis
def keep(name, key):
    state.settings[name] = state[key]


def settings(where):
    """The AI settings: one set of values, wherever they are shown."""
    def of(name):
        key = f"{name}_{where}"
        state[key] = state.settings[name]
        return {"key": key, "on_change": keep, "args": (name, key)}
    a, b, c = st.columns(3)
    a.selectbox("해석 AI", list(PROVIDERS), format_func=PROVIDERS.get, **of("provider"))
    b.selectbox("AI 생각 수준", list(EFFORTS), format_func=EFFORTS.get, disabled=state.settings["provider"] != "claude",
                help="낮출수록 빠르고 싸지만 작은 부품을 놓칠 수 있습니다.", **of("effort"))
    c.number_input("최대 해석 횟수", 1, 5, **of("rounds"),
                   help="검증을 통과하지 못하면 이유를 붙여 AI에게 다시 묻습니다. 그 횟수의 한도입니다.")


@st.dialog("새 도면 분석", width="medium")
def new_analysis():
    file = st.file_uploader("도면 PDF", type=["pdf"])
    hint = st.text_area("AI에게 줄 추가 지시 (선택)", placeholder="예) 바닥판은 20T입니다. 배관은 구매품으로 처리하세요.", height=90)
    settings("new")
    st.warning("분석하면 도면 이미지와 글자가 선택한 AI 서비스로 전송됩니다. 고객사 도면 반출 규정을 확인하세요.")
    if st.button("분석 시작", type="primary", disabled=not file or bool(running())):
        UPLOADS.mkdir(parents=True, exist_ok=True)
        path = UPLOADS / f"{datetime.now():%Y%m%d_%H%M%S}_{Path(file.name).name}"
        path.write_bytes(file.getvalue())
        launch(path, hint)
        st.rerun()


def start_button(key):
    busy = bool(running())
    if st.button("새 도면 분석", type="primary", key=key, disabled=busy,
                 help="지금 도는 분석이 끝나면 시작할 수 있습니다." if busy else None):
        new_analysis()


# ---------------------------------------------------------------- which result is open
def results():
    """Every analysed drawing with its results, newest first: {drawing number: [{run, code, name, verdict}, ...]}."""
    found = {}
    for path in sorted(library.OUTPUT.glob("*/summary.json"), key=lambda p: p.parent.name, reverse=True):
        run = path.parent
        try:
            rows = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        try:
            pdf = json.loads((run / "job.json").read_text(encoding="utf8"))["pdf"]
        except (OSError, ValueError, KeyError):
            pdf = run.name
        for r in rows:
            found.setdefault(library.drawing_key(r["code"], pdf), []).append(
                {"run": run.name, "code": r["code"], "name": r.get("name") or "", "verdict": r["verdict"]})
    return found


def show(key, run, part=""):
    state.open = {"key": key, "run": run, "part": part}


def follow_link(found):
    """Open what the address asks for (?code=...&part=...), once: afterwards the chooser decides again."""
    code, part = st.query_params.get("code"), st.query_params.get("part", "")
    if code is None:
        return
    st.query_params.clear()
    if code not in found:
        state.missing = code
        return
    held = next((d["run"] for d in library.drawings() if d["code"] == code), None)  # the run the part IDs belong to
    runs = [r["run"] for r in found[code]]
    show(code, held if held in runs else runs[0], part)


def opened(found):
    """(drawing number, result) to show: what was open, else the newest."""
    now = state.get("open") or {}
    row = next((r for r in found.get(now.get("key"), []) if r["run"] == now["run"]), None)
    if row is None:
        key = next(iter(found))
        row = found[key][0]
        show(key, row["run"])
    return state.open["key"], row


def when(run):
    """20261230_123851_... -> 2026-12-30 12:38"""
    return f"{run[:4]}-{run[4:6]}-{run[6:8]} {run[9:11]}:{run[11:13]}" if library.RUN.match(run) else run[:20]


def bar(found, key, row):
    """The drawing chooser and what can be done with the drawing, on one line."""
    def title(k):
        return " · ".join(t for t in (k, found[k][0]["name"], found[k][0]["verdict"]) if t)

    state.drawing, state.result = key, row["run"]
    rows = {r["run"]: r for r in found[key]}
    with st.container(horizontal=True, vertical_alignment="center", key="bar"):
        st.selectbox("도면", list(found), key="drawing", format_func=title, label_visibility="collapsed", width=520,
                     on_change=lambda: show(state.drawing, found[state.drawing][0]["run"]))
        st.html(ui.verdict(row["verdict"]), width="content")
        if len(rows) > 1:
            old = row["run"] != found[key][0]["run"]
            with st.popover(f"이전 결과 보는 중 · {when(row['run'])}" if old else f"이전 결과 {len(rows) - 1}"):
                st.radio("이 도면의 분석 결과", list(rows), key="result", on_change=lambda: show(key, state.result),
                         format_func=lambda r: f"{when(r)} · {rows[r]['verdict']}" + (" · 최신" if r == found[key][0]["run"] else ""))
        st.space("stretch")
        book = library.OUTPUT / row["run"] / "BOM.xlsx"
        if book.is_file():
            st.download_button("BOM 엑셀", book.read_bytes, f"{row['run']}_BOM.xlsx", on_click="ignore")
        start_button("new")


# ---------------------------------------------------------------- one result
def register_new():
    """Give part IDs to results the library does not hold yet; looked at once per visit and after each analysis."""
    if state.get("synced"):
        return
    state.synced = True
    try:
        problems = []
        if library.pending():
            with st.spinner("부품 ID를 붙이는 중입니다. 도면 한 장에 몇 초 걸립니다."):
                _, problems = library.sync()
    except Exception as exc:  # noqa: BLE001 - the result itself can still be looked at
        problems = [f"{type(exc).__name__}: {exc}"]
    if problems:
        st.warning("부품 목록에 등록하지 못한 결과가 있습니다. 그 도면은 부품 ID가 비어 보입니다.")
        st.text("\n".join(problems))


def part_ids(key, run):
    """Member id -> part ID, when this run is the one the parts library holds for the drawing."""
    if not any(d["code"] == key and d["run"] == run for d in library.drawings()):
        return {}
    return {m: r["부품 ID"] for r in library.bom(key) for m in r["구성 id"].split(", ")}


@st.cache_data(show_spinner=False, max_entries=4)
def screen(folder, stamp, code, ids, pick):
    """The comparison page; `stamp` and `ids` make a new one when the result or its IDs change."""
    return compare.page(Path(folder), code, dict(ids), pick)


def body(key, row):
    folder = library.OUTPUT / row["run"] / row["code"]
    try:
        result = json.loads((folder / "result.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        st.error("이 결과는 파일이 없거나 읽을 수 없습니다. 다른 결과를 고르거나 다시 분석하세요.")
        st.text(folder / "result.json")
        return
    if result.get("verdict") == "실패":
        st.error("이 도면은 분석하지 못했습니다.")
        st.text("\n".join(result.get("reasons", [])))
        return
    with st.container(key="fill_compare"):
        try:
            ids = tuple(sorted(part_ids(key, row["run"]).items()))
            with st.spinner("3D와 도면을 여는 중입니다."):
                html = screen(str(folder), (folder / "result.json").stat().st_mtime_ns, row["code"], ids, state.open["part"])
        except Exception as exc:  # noqa: BLE001 - an incomplete folder must not take the page down
            st.error("3D와 도면을 열 수 없습니다. 결과 폴더의 파일이 빠졌거나 손상되었습니다.")
            st.text(f"{type(exc).__name__}: {exc}")
        else:
            st.iframe(html, height=700, alt="3D와 도면 비교")
    more(folder, row, result)


def more(folder, row, result):
    """What is only needed now and then. Each part is made when it is opened."""
    def fold(title, key):
        return st.expander(title, key=key, on_change="rerun")

    with st.container(key="more", gap="xsmall"):
        for title, key, fill in (("검증 수치", "f_numbers", numbers), ("AI의 가정과 질문", "f_notes", notes),
                                 ("뷰별 검증 그림", "f_pictures", pictures), ("파일 받기", "f_files", files),
                                 ("이 도면만 다시 해석", "f_again", again)):
            box = fold(title, key)
            if box.open:
                with box:
                    fill(folder, row, result)


def numbers(folder, row, result):
    st.dataframe(pd.DataFrame([
        {"뷰": v["id"], "방향": v["direction"], "종류": v["role"], "축척": v["scale"], "도면선 설명": v["explained"],
         "모델선 일치": v["supported"]} for v in result.get("views", [])]), hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="percent", help=h) for c, h in (
            ("도면선 설명", "도면에 그려진 선 가운데 3D로 설명되는 비율"), ("모델선 일치", "3D의 선 가운데 도면에 실제로 있는 비율"))})
    lines = [f"형상 겹침: {c}" for c in result.get("clashes") or []]
    lines.append(f"AI 해석 {result.get('rounds', '?')}회 중 {result.get('best_round', '?')}회차 결과를 썼습니다.")
    for i, u in enumerate(result.get("usage") or [], 1):
        if u and (u.get("wall_seconds") or u.get("cost_usd")):
            lines.append(f"{i}회차: {u.get('wall_seconds', '?')}초" + (f" · 약 ${u['cost_usd']:.2f}" if u.get("cost_usd") else ""))
    st.text("\n".join(lines))


def notes(folder, row, result):
    if result.get("summary"):
        st.text(result["summary"])
    left, right = st.columns(2, gap="large")
    for col, title, texts in ((left, "질문", result.get("questions")), (right, "가정", result.get("assumptions"))):
        with col:
            st.markdown(f"**{title}**")
            st.html(ui.listing(texts) if texts else '<p class="plain">없음</p>')


def pictures(folder, row, result):
    images = sorted((folder / "check").glob("*.png"))
    st.caption("빨간 선은 3D를 그 뷰로 투영한 선, 자홍색 상자는 3D에 없는 도면선입니다." if images else "저장된 그림이 없습니다.")
    cols = st.columns(2)
    for i, img in enumerate(images):
        cols[i % 2].image(str(img), caption=img.stem, width="stretch")


def files(folder, row, result):
    names = [("3D STEP", "model.step"), ("3D 뷰어 HTML", "viewer.html"), ("AI 답 (JSON)", f"ai_round{result.get('best_round')}.json")]
    there = [(name, folder / file) for name, file in names if (folder / file).is_file()]
    with st.container(horizontal=True):
        for name, path in there:
            st.download_button(name, path.read_bytes, f"{row['code']}_{path.name}", key=f"get_{path.name}", on_click="ignore")
    if not there:
        st.caption("받을 파일이 없습니다.")


def again(folder, row, result):
    pdf = folder.parent / "source.pdf"
    if not pdf.is_file():
        st.caption("원본 PDF가 결과 폴더에 없어 다시 해석할 수 없습니다.")
        return
    hint = st.text_area("추가 지시", key=f"hint_{row['run']}_{row['code']}", height=90,
                        placeholder="예) 측벽은 바닥판 위에 올라갑니다. DETAIL A 블록도 넣으세요.")
    settings("again")
    st.caption("도면 이미지와 글자가 선택한 AI 서비스로 전송됩니다.")
    if st.button("다시 해석", disabled=bool(running())):
        launch(pdf, hint, row["code"])
        st.rerun()


# ---------------------------------------------------------------- the page
state.setdefault("settings", {"provider": "claude", "rounds": 3, "effort": ""})
found = results()
settle(found)
follow_link(found)
# These two containers are always there, so the 3D frame below keeps its place and is not loaded again.
with st.container(key="strip"):
    if running():
        st.fragment(strip, run_every=2)()
with st.container(key="notices"):
    register_new()
    if state.get("failed"):
        failure()
    if state.get("missing"):
        st.warning("링크에 적힌 도면의 분석 결과가 없습니다.")
        st.text(state.pop("missing"))
if found:
    key, row = opened(found)
    bar(found, key, row)
    body(key, row)
else:
    with st.container(horizontal_alignment="center", key="empty"):
        st.space("large")
        st.subheader("아직 분석한 도면이 없습니다", anchor=False, text_alignment="center")
        st.text("도면 PDF를 올리면 부품을 읽어 3D와 BOM을 만들고, 도면과 나란히 보여 줍니다.", text_alignment="center")
        start_button("first")
