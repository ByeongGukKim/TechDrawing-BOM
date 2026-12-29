"""Analysis page: upload drawings, let the AI interpret them, see what the code verified."""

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

import library  # noqa: E402

OUTPUT = HERE / "output"
UPLOADS = HERE / "input" / "uploads"
LOGS = OUTPUT / "logs"

st.title("도면 → 3D · BOM  v2")
st.caption("AI가 도면을 해석하고, 코드가 도면과 겹쳐 검증합니다. 검증을 통과하지 못하면 이유를 붙여 AI에게 다시 묻습니다.")

with st.sidebar:
    st.header("설정")
    provider = st.radio("해석 AI", ["claude", "codex"], format_func=lambda p: "Claude CLI" if p == "claude" else "Codex CLI")
    rounds = st.slider("최대 해석 횟수", 1, 5, 3)
    effort = st.selectbox("AI 생각 수준", ["", "medium", "low"], disabled=provider != "claude",
                          format_func=lambda e: {"": "기본 (정확)", "medium": "보통 (빠름)", "low": "낮음 (가장 빠름)"}[e],
                          help="낮출수록 빠르고 싸지만 작은 부품을 놓칠 수 있습니다.")
    st.warning("분석하면 도면 이미지와 글자가 선택한 AI 서비스로 전송됩니다. 고객사 도면 반출 규정을 확인하세요.")


def launch(pdf, hint, only=None):
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{datetime.now():%Y%m%d_%H%M%S}_{pdf.stem[:30]}.log"
    cmd = [sys.executable, "-X", "utf8", "-u", str(HERE / "pipeline.py"), str(pdf), "--provider", provider,
           "--rounds", str(rounds), "--hint", hint] + (["--effort", effort] if effort and provider == "claude" else [])
    if only:
        cmd += ["--only", only]
    with log.open("wb") as out:
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=out, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    st.session_state.job = {"proc": proc, "log": log, "name": pdf.name, "started": time.time()}


def read_log(log):
    pct, msg, root, lines = 0, "시작", None, []
    for line in log.read_text(encoding="utf8", errors="replace").splitlines():
        if line.startswith("PROGRESS "):
            event = json.loads(line[9:])
            pct, msg = event["pct"], event["msg"]
        elif line.startswith("OUTPUT:"):
            root = Path(line[7:].strip())
        elif " round " in line or "Error" in line or "Traceback" in line:
            lines.append(line)
    return pct, msg, root, lines


# ---------------------------------------------------------------- analysis
job = st.session_state.get("job")
if job:
    code = job["proc"].poll()
    pct, msg, root, lines = read_log(job["log"])
    elapsed = int(time.time() - job["started"])
    if code is None:
        st.info(f"분석 중 · {job['name']} · {elapsed // 60}분 {elapsed % 60}초")
        st.progress(min(int(pct), 100) / 100, text=msg)
        for line in lines[-6:]:
            st.text(line)
        time.sleep(3)
        st.rerun()
    else:
        st.session_state.job = None
        if code == 0 and root:
            st.success(f"분석 완료 · {job['name']}")
            st.session_state.pick = root.name
        else:
            st.error(f"분석 실패 (종료 코드 {code}). 로그: {job['log']}")
            st.code("\n".join(job["log"].read_text(encoding="utf8", errors="replace").splitlines()[-15:]))
else:
    with st.form("new"):
        files = st.file_uploader("도면 PDF", type=["pdf"], accept_multiple_files=False)
        hint = st.text_area("AI에게 줄 추가 지시 (선택)", placeholder="예) 바닥판은 20T입니다. 배관은 구매품으로 처리하세요.")
        if st.form_submit_button("분석 시작", type="primary") and files:
            UPLOADS.mkdir(parents=True, exist_ok=True)
            path = UPLOADS / f"{datetime.now():%Y%m%d_%H%M%S}_{Path(files.name).name}"
            path.write_bytes(files.getvalue())
            launch(path, hint)
            st.rerun()

# ---------------------------------------------------------------- results
st.divider()
folders = sorted((p for p in OUTPUT.glob("*") if (p / "summary.json").is_file()), reverse=True)
if not folders:
    st.write("아직 결과가 없습니다.")
    st.stop()


def label(p):
    rows = json.loads((p / "summary.json").read_text(encoding="utf8"))
    return f"{p.name[:15]} · " + ", ".join(f"{r['code']} {r['verdict']}" for r in rows)


def part_ids(run, code):
    """Member id -> part ID, when this run is the one the parts library holds for the drawing."""
    keys = [d["code"] for d in library.drawings() if d["run"] == run and (d["code"] == code or d["code"].endswith(f" {code}"))]
    return {m: r["부품 ID"] for k in keys for r in library.bom(k) for m in r["구성 id"].split(", ")}


names = [p.name for p in folders]
pick = st.session_state.get("pick")
index = names.index(pick) if pick in names else 0
root = folders[st.selectbox("결과", range(len(folders)), index=index, format_func=lambda i: label(folders[i]))]
summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
if (root / "BOM.xlsx").is_file():
    st.download_button("BOM 엑셀 (전체)", (root / "BOM.xlsx").read_bytes(), f"{root.name}_BOM.xlsx")

tabs = st.tabs([f"{r['code']} · {r['verdict']}" for r in summary])
for tab, row in zip(tabs, summary):
    with tab:
        folder = root / row["code"]
        result = json.loads((folder / "result.json").read_text(encoding="utf8"))
        verdict = result["verdict"]
        (st.success if verdict == "통과" else st.error if verdict == "실패" else st.warning)(
            f"{verdict}" + (" · " + " / ".join(result["reasons"]) if result["reasons"] else ""))
        if verdict == "실패":
            continue
        st.write(result.get("summary", ""))
        if (folder / "viewer.html").is_file():
            st.iframe(folder / "viewer.html", height=900)
        st.subheader("BOM (용접 전 부품)")
        table = pd.DataFrame(result["bom"])
        ids = part_ids(root.name, row["code"])
        if ids and len(table):
            table.insert(0, "부품 ID", [ids.get(m.split(", ")[0], "") for m in table["구성 id"]])
            st.caption("부품 ID는 '부품 목록' 화면에서 바꿀 수 있습니다.")
        st.dataframe(table, width="stretch", hide_index=True)
        left, right = st.columns(2)
        with left:
            st.subheader("검증")
            st.dataframe(pd.DataFrame([
                {"뷰": v["id"], "방향": v["direction"], "종류": v["role"], "축척": v["scale"],
                 "도면선 설명": f"{v['explained']:.0%}", "모델선 일치": f"{v['supported']:.0%}"} for v in result["views"]
            ]), hide_index=True, width="stretch")
            if result.get("clashes"):
                st.write("형상 겹침:", result["clashes"])
            st.caption(f"AI 해석 {result['rounds']}회 · 채택 {result['best_round']}회차 결과")
            for i, u in enumerate(result.get("usage") or [], 1):
                if u:
                    cost = f" · 약 ${u['cost_usd']:.2f}" if u.get("cost_usd") else ""
                    st.caption(f"{i}회차: {u.get('wall_seconds', '?')}초{cost}")
        with right:
            st.subheader("AI의 가정과 질문")
            for a in result.get("assumptions", []):
                st.write("· 가정:", a)
            for q in result.get("questions", []):
                st.write("· **확인 필요:**", q)
            for w in result.get("warnings", []):
                st.caption(f"경고: {w}")
        st.subheader("뷰별 검증 그림")
        st.caption("빨간 선 = 3D를 그 뷰로 투영한 선, 자홍색 상자 = 3D에 없는 도면선")
        images = sorted((folder / "check").glob("*.png"))
        cols = st.columns(2)
        for i, img in enumerate(images):
            cols[i % 2].image(str(img), caption=img.stem, width="stretch")
        files = [("3D STEP", "model.step"), ("3D 뷰어 HTML", "viewer.html"), ("AI 답(JSON)", f"ai_round{result['best_round']}.json")]
        cols = st.columns(len(files))
        for col, (name, file) in zip(cols, files):
            if (folder / file).is_file():
                col.download_button(name, (folder / file).read_bytes(), f"{row['code']}_{file}", key=f"{root.name}{row['code']}{file}")
        with st.expander("지시를 덧붙여 이 도면만 다시 해석"):
            more = st.text_area("추가 지시", key=f"hint{root.name}{row['code']}",
                                placeholder="예) 측벽은 바닥판 위에 올라갑니다. DETAIL A 블록도 넣으세요.")
            if st.button("다시 해석", key=f"again{root.name}{row['code']}") and not st.session_state.get("job"):
                launch(root / "source.pdf", more, row["code"])
                st.rerun()
