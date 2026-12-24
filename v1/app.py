"""Local drawing review dashboard."""
import base64
import hashlib
import io
import json
import re
import time
from html import escape

import pymupdf as fitz
import streamlit as st
from PIL import Image

from analysis_job import launch, poll
from map_viewer import show_map
from review_book import individual_parts
from run_local import BASE

st.set_page_config(page_title="BP · 도면 분석", layout="wide")


def save_pdf(content):
    digest = hashlib.sha256(content).hexdigest()
    folder = BASE / "input" / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    pdf = folder / f"{digest}.pdf"
    if not pdf.exists():
        pdf.write_bytes(content)
    return pdf


def prepare_pdfs(uploads, update):
    pages = {}
    with fitz.open() as merged:
        for done, upload in enumerate(uploads):
            update(5*done//len(uploads), 'PDF 준비', f'파일 {done}/{len(uploads)} 완료 · {upload.name}')
            pdf = save_pdf(upload.getbuffer())
            try:
                with fitz.open(pdf) as source:
                    if not source.is_pdf or source.needs_pass or not len(source):
                        raise ValueError("암호가 없고 페이지가 있는 PDF가 필요합니다.")
                    first = len(merged) + 1
                    if len(uploads) > 1:
                        merged.insert_pdf(source)
                    pages.update({i + first: (upload.name, i + 1) for i in range(len(source))})
            except (RuntimeError, ValueError, fitz.FileDataError) as error:
                raise ValueError(f"{upload.name} 파일을 확인하세요. {error}") from error
        if len(uploads) > 1:
            pdf = save_pdf(merged.tobytes())
    return pdf, pages


def png_uri(data):
    # A data URI keeps Streamlit from resizing the bitmap to its CSS width.
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


@st.cache_data(max_entries=60, show_spinner=False)
def raster_preview(path, height, uniform=False, width="stretch"):
    with fitz.open(path) as pdf:
        page = pdf[0]
        # Preserve the common comparison frame, with four samples per CSS pixel.
        frame_width = 4*width if isinstance(width,int) else 2400
        frame_height = round(frame_width*height/900)
        zoom = min(frame_width/page.rect.width, frame_height/page.rect.height)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom,zoom))
        if not uniform:
            return png_uri(pix.tobytes("png"))
        frame = Image.new("RGB",(frame_width,frame_height),"white")
        frame.paste(Image.frombytes("RGB",(pix.width,pix.height),pix.samples),
                    ((frame.width-pix.width)//2,(frame.height-pix.height)//2))
        buf = io.BytesIO()
        frame.save(buf,format="PNG")
        return png_uri(buf.getvalue())


@st.cache_data(max_entries=8, show_spinner=False)
def map_preview(path):
    with fitz.open(path) as pdf:
        page = pdf[0]
        # Glyphs as paths avoid font substitution in the browser.
        try:
            svg = page.get_svg_image(text_as_path=True)
            if svg.startswith("<svg") and len(svg.encode("utf8")) <= 12_000_000:
                return svg
        except (ValueError, RuntimeError):
            pass
        # Bound memory and message size for exceptionally complex drawings.
        zoom = min(4096/page.rect.width, 3072/page.rect.height)
        return png_uri(page.get_pixmap(matrix=fitz.Matrix(zoom,zoom)).tobytes("png"))


def preview(path, height, label, *, uniform=False, width="stretch"):
    if path.suffix == ".pdf":
        st.image(raster_preview(str(path), height, uniform, width), width=width)
        code = path.parent.name
        st.download_button(label, path.read_bytes, file_name=f"{code}_{path.name}",
                           mime="application/pdf",key=str(path),on_click="ignore")
    else:
        with Image.open(path) as image:
            image.thumbnail((900,height))
            st.image(image)


@st.dialog("부품 이미지",width="large")
def part_dialog(root, row, mark, pages, group):
    code, _, label, kind, spec, qty = row[:6]
    st.subheader(f"{code} · {label}　{kind}")
    count = f"{qty}개" if isinstance(qty,int) else f"수량 미확정 · {row[10]}곳 검출"
    st.caption("　·　".join(filter(None,[count,group])))
    preview(root/row[7], 500, "부품 PDF", uniform=True)
    if spec and spec!="미확정":
        st.text(f"규격　{spec}")
    if mark:
        page,source=mark[2],mark[5]
        filename,number=pages[page] if pages else ("PDF",page)
        origin="동일 크기 형상 후보 · 부품 일치 여부 확인 필요" if source=="동일 크기 형상 후보" else f"치수선 연결 위치 {source}"
        st.caption(f"{filename} {number}쪽 · {origin}")
    st.caption(row[8])


LOGO = """<div class="bp-brand">
<strong>BP</strong> 도면 부품 분석</div>"""


def esc(value):
    return escape(str(value), quote=True)


def panel(key, **kwargs):
    return st.container(key=key, gap=None, **kwargs)


def action_row(key, label, markup, selected=False):
    """A native keyboard-accessible button over a formatted row."""
    with panel(key):
        st.html(f'<div class="bp-choice {"chosen" if selected else ""}">{markup}</div>')
        return st.button(label, key="click_" + key, width="stretch")


def pdf_button(path, label, key, *, primary=False, small=False, name=None, help=None):
    if path.is_file():
        st.download_button(label, path.read_bytes, file_name=name or path.name, key=key,
                           mime="application/pdf", on_click="ignore", help=help,
                           icon=":material/description:" if small else ":material/download:",
                           type="primary" if primary else "tertiary" if small else "secondary")


def open_drawing(code):
    st.session_state.selected_code = code
    st.session_state.pop("filter_drawings", None)
    st.switch_page(DETAIL)


def sidebar(docs, current, has_summary, elapsed):
    with st.sidebar:
        st.html(LOGO)
        if st.button("업로드 화면으로", icon=":material/arrow_back:", key="back_upload", width="stretch"):
            st.switch_page(UPLOAD)
        if has_summary and st.button("공통 부품 총집계", key="summary_link", width="stretch",
                                     icon=":material/grid_view:", type="primary" if current is None else "secondary"):
            st.switch_page(SUMMARY)
        st.html(f'<div class="bp-nav-label">도면 목록 <span>{len(docs)}</span></div>')
        query = st.text_input("도면번호 또는 품명 검색", key="filter_drawings",
                              label_visibility="collapsed", icon=":material/search:",
                              placeholder="도면번호 또는 품명 검색").strip().casefold()
        matches = [d for d in docs if query in f"{d[0]} {d[1]}".casefold()]
        if not matches:
            st.caption("일치하는 도면이 없습니다.")
        with panel("drawing_links"):
            for doc in matches:
                code, name = doc[:2]
                markup = (f'<span class="bp-sheet"></span><div><b>{esc(code)}</b>'
                          f'<small>{esc(name)}</small></div>')
                if action_row(f"nav_{code}", f"{code} · {name}", markup, code == current):
                    open_drawing(code)
        st.html(f'<div class="bp-status">분석 완료 {elapsed}<span>도면 {len(docs)}개</span></div>')


def report_picker(root, docs):
    with st.popover("도면별 부품 PDF 다운로드", icon=":material/layers:", key="all_reports"):
        st.caption("원본과 위치도 뒤에 부품별 추출 PDF가 이어집니다. CAD에서 축척을 확인하세요.")
        for doc in docs:
            code, name = doc[:2]
            pdf_button(root/"reports"/f"{code}.pdf", f"{code} · {name}", f"list_{root.name}_{code}")


def result_header(root, detail):
    title = "도면 상세" if detail else "공통 부품 총집계"
    with panel("result_header", horizontal=True, vertical_alignment="center"):
        st.html(f'<div class="bp-crumb"><span>분석 결과</span><i>›</i>{title}</div>', width="stretch")
        pdf_button(root/"reports"/"BOM_common.pdf", "부품 집계 PDF", "common_report")
        path = root/"BOM_통합분석.xlsx"
        if path.is_file():
            st.download_button("Excel 저장", path.read_bytes, file_name=path.name, key="excel_report",
                               icon=":material/table_view:", on_click="ignore")


def part_list(root, parts, pages, dimensions, membership):
    with panel("part_table"):
        st.html(f'<div class="bp-table-title">부품별 구성 <span>{len(parts)}</span><small>단위　mm</small></div>')
        layout = [2, .75, 1.7, 2.05, 1.3, 1.05, 1.24]
        with panel("parts_head"):
            headers = st.columns(layout, gap=None)
            for cell, title in zip(headers, ["부품", "수량", "기재 치수 (mm)", "가공 지시 후보",
                                             "집계 PDF 번호", "이미지", "규격 근거"]):
                cell.html(f"<span>{title}</span>")
        for row in parts:
            code, label, qty = row[0], row[2], row[5]
            mark = dimensions.get((code, label))
            group = membership.get((code, label))
            color = row[11] if len(row)>11 and re.fullmatch(r"#[0-9a-fA-F]{6}", str(row[11])) else "#345474"
            with panel("partrow_" + label):
                part, count, size, note, common, view, file = st.columns(layout, gap=None, vertical_alignment="center")
                part.html(f'<div class="bp-part"><b style="color:{color}">{esc(label)}</b>{esc(row[3])}</div>')
                count.html(f'<b>{qty}</b>' if isinstance(qty, int) else f"미확정 ({row[10]}곳)")
                value = f"{mark[3] or '—'} × {mark[4] or '—'}" if mark else "—"
                origin = f"PDF {mark[2]}쪽 · {mark[5]}" if mark else ""
                size.html(f'<span title="{esc(origin)}">{esc(value)}</span>')
                note.html(f'<span class="bp-muted">{esc(mark[7] if mark and len(mark)>7 and mark[7] else "—")}</span>')
                ref = group.split(" · ")[0].split()[-1] if group else "—"
                common.html(f'<span title="{esc(group or "")}">{esc(ref)}</span>')
                if view.button("보기", key="view_" + label, icon=":material/image:", type="tertiary"):
                    part_dialog(root, row, mark, pages, group)
                if mark:
                    path = root / mark[6]
                    with file:
                        pdf_button(path, "치수 PDF", "dim_"+label, small=True, name=f"{code}_{path.name}")
                else:
                    file.html('<span title="연결된 기재 치수가 없습니다">—</span>')


@st.dialog("원본 도면", width="large")
def original_dialog(folder):
    for path in sorted(folder.glob("full_page*.pdf")):
        preview(path, 900, f"{path.stem} PDF")


def drawing(root, doc, data, pages, dimensions, membership):
    code, name = doc[:2]
    docs = data["docs"]
    parts = [r for r in data["rows"] if r[0] == code]
    qty = sum(r[10] for r in parts)
    measured = sum((code, r[2]) in dimensions for r in parts)
    with panel("drawing_title", horizontal=True, vertical_alignment="center"):
        st.html(f'<h1 class="bp-code">{esc(code)} <span>{esc(name)}</span></h1>', width="stretch")
        if len(docs)>1:
            index = docs.index(doc)
            if st.button("", icon=":material/chevron_left:", help="이전 도면", key="prev_doc",
                         disabled=index==0, type="tertiary"):
                open_drawing(docs[index-1][0])
            st.html(f'<span class="bp-muted">{index+1} / {len(docs)}</span>', width="content")
            if st.button("", icon=":material/chevron_right:", help="다음 도면", key="next_doc",
                         disabled=index+1==len(docs), type="tertiary"):
                open_drawing(docs[index+1][0])
            report_picker(root, docs)
        pdf_button(root/"reports"/f"{code}.pdf", "도면 개별 부품 PDF", "drawing_report", primary=True)
    source = ""
    if pages:
        names = " · ".join(f"{pages[int(i)][0]} ({pages[int(i)][1]}쪽)" for i in str(doc[2]).split(","))
        source = f'<details><summary>원본 파일</summary>{esc(names)}</details>'
    st.html(f'<div class="bp-meta">PDF {esc(doc[2])}쪽　 ·　 부품 후보 {len(parts)}종　 ·　 검출 위치 {qty}개　 ·　 기재 치수 발췌 {measured}종{source}</div>')
    mode = st.segmented_control("보기", ["부품 위치도", "3D 조립 · 용접 전 부품"],
                                default="부품 위치도", label_visibility="collapsed", key="drawing_mode")
    if mode == "3D 조립 · 용접 전 부품":
        with st.container(horizontal=True,vertical_alignment="center"):
            st.caption("용접 전 구성 검토　·　완성품 1개 기준",width="stretch")
            if st.button("원본 도면 보기", key="original", type="tertiary"):
                original_dialog(root/code)
        try:
            from assembly.panel import show_assembly
            with st.container(key="assembly_review",gap="small"):
                show_assembly(root, code, dimensions)
        except ImportError as error:
            st.error(f"3D 모듈을 불러오지 못했습니다. requirements.txt를 설치하세요. {error}")
        return
    with panel("location"):
        with panel("map_bar", horizontal=True, vertical_alignment="center"):
            st.html('<b>부품 위치도</b>', width="content")
            if st.button("원본 도면 보기", key="original", type="tertiary"):
                original_dialog(root/code)
            path = root / doc[7]
            pdf_button(path, "위치도 PDF", "map_pdf", small=True, name=f"{code}_{path.name}")
        show_map(map_preview(str(path)), key=f"viewer_{root.name}_{code}")
    part_list(root, parts, pages, dimensions, membership)

def summary_list(groups, singles):
    with panel("summary_list"):
        with panel("group_tabs", horizontal=True):
            for value, label, count in [(False, "공통 형상", len(groups)), (True, "개별 부품", len(singles))]:
                active = (st.session_state.get("individual", False) or not groups) == value
                st.button(f"{label}　{count}", key=f"tab_{value}", type="primary" if active else "tertiary",
                          disabled=not count, on_click=st.session_state.update, args=({"individual": value},))
        individual = st.session_state.get("individual", False) or not groups
        if individual:
            fields = ["번호", "도면번호", "부품", "수량"]
            rows = [(ref, item["code"], item["label"], item["qty"]) for ref, item in singles]
        else:
            fields = ["그룹", "규격 (mm)", "도면", "수량", "가공"]
            rows = [(g["id"], g["size"], g["drawings"], g["total"], len(g["variants"])) for g in groups]
        if not rows:
            st.caption("표시할 부품이 없습니다.")
            return None, None
        style = "bp-single" if individual else "bp-group"
        def row_html(values):
            cells = "".join(f"<span>{esc(v)}</span>" for v in values)
            return f'<div class="{style}">{cells}</div>'
        st.html(f'<div class="bp-labels">{row_html(fields)}</div>')
        key = "single_id" if individual else "group_id"
        selected = st.session_state.get(key, rows[0][0])
        with panel("group_rows"):
            for values in rows:
                ref = values[0]
                if action_row("group_"+ref, f"{ref} 선택", row_html(values), selected == ref):
                    st.session_state[key] = ref
                    st.rerun()
        index = next((n for n, row in enumerate(rows) if row[0]==selected), 0)
        return (None, singles[index]) if individual else (groups[index], None)


def compare_item(root, item, variant, ref):
    code, label = item["code"], item["label"]
    with panel(f"compare_{code}_{label}"):
        img, part, note, qty, jump = st.columns([.85, 1.95, 1.85, .54, .7], gap=None, vertical_alignment="center")
        img.image(raster_preview(str(root/item["path"]), 840, True, 54), width=54)
        desc = f"{item['name']} · {item.get('size') or '규격 미확인'}"
        if item.get("rotation"):
            desc += f" · 비교 시 {item['rotation']}° 회전"
        part.html(f'<div title="{esc(desc)}"><b>{esc(code)}</b><small>{esc(label)}　/　{esc(ref)}</small></div>')
        processing = variant["note"] if variant else item.get("note") or "미확인"
        subtotal = f"소계 {variant['total']}개" if variant else item["reason"]
        note.html(f'<div>{esc(processing)}<small>{esc(subtotal)}</small></div>')
        qty.html(f"<b>{esc(item['qty'])}</b>")
        if jump.button("보기", type="tertiary", key=f"jump_{code}_{label}", help="도면 위치도 보기"):
            open_drawing(code)
        with part.popover("부품 PDF", icon=":material/description:", key=f"item_{code}_{label}", type="tertiary"):
            st.text(desc)
            preview(root/item["path"], 490, "부품 PDF", uniform=True, width=220)
            if item.get("evidence"):
                path = root/item["evidence"]
                pdf_button(path, "치수 PDF", f"proof_{code}_{label}", name=f"{code}_{path.name}")


def common_parts(root, docs, data, summary):
    groups = summary["groups"]
    singles = list(individual_parts(groups, summary["excluded"]))
    with panel("summary_title", horizontal=True, vertical_alignment="center"):
        st.html('<h1>공통 부품 총집계</h1>', width="stretch")
        report_picker(root, docs)
    st.html(f'<div class="bp-meta">도면 {len(docs)}개　 ·　 부품 후보 {len(data["rows"])}종</div>')
    values = [("공통 형상", len(groups), "종"), ("공통 형상 수량", sum(g["total"] for g in groups), "개"),
              ("가공별 구분", sum(len(g["variants"]) for g in groups), "개"), ("개별 부품", len(singles), "건")]
    metrics = "".join(f"<div><small>{label}</small><b>{count:,}</b>{unit}</div>" for label, count, unit in values)
    st.html(f'<div class="bp-stats">{metrics}</div>')
    with panel("comparison"):
        left, right = st.columns([45,55], gap="medium")
        with left:
            group, single = summary_list(groups, singles)
        if not group and not single:
            return
        with right, panel("group_detail"):
            if group:
                ref, size, total = group["id"], group["size"], group["total"]
                count = f"도면 {group['drawings']}개　 ·　 가공 구분 {len(group['variants'])}종"
                status = "축척 환산 포함" if group["estimated"] else "기재 치수 일치"
                entries = [(i, v, f"{ref}-{n}") for n,v in enumerate(group["variants"],1) for i in v["items"]]
            else:
                ref, item = single
                size, total = item.get("size"), item["qty"]
                count = item["reason"]
                status = "개별 부품"
                entries = [(item, None, ref)]
            spec = f"{size} mm" if size else "규격 미확인"
            total_text = f"{total}개" if isinstance(total,int) else "미확정"
            status_style = "exact" if status == "기재 치수 일치" else ""
            st.html(f"""<div class="bp-group-title"><span>{esc(ref)}</span>{esc(spec)}
                       <b>{"형상 합계" if group else "수량"}　{total_text}</b></div>
                       <div class="bp-group-status">{esc(count)}<span class="{status_style}">●　{status}</span></div>
                       <div class="bp-compare-head"><span>형상</span><span>도면번호 / 부품</span>
                       <span>가공 지시 후보</span><span>수량</span><span>위치도</span></div>""")
            for item, variant, number in entries:
                compare_item(root, item, variant, number)
            if group:
                st.caption("소계는 형상 합계에 포함됩니다. ‘약’은 축척 환산값입니다.")


def results(detail):
    state = st.session_state
    if "result" not in state:
        st.switch_page(UPLOAD)
    files, root, pages, *timing = state.result
    if not (root/"bom_data.json").is_file():
        st.warning("저장된 분석 결과를 찾지 못했습니다.")
        if st.button("업로드 화면으로", icon=":material/arrow_back:"):
            st.switch_page(UPLOAD)
        return
    data = json.loads((root/"bom_data.json").read_text(encoding="utf8"))
    docs = data["docs"]
    summary_file = root/"part_groups.json"
    summary = json.loads(summary_file.read_text(encoding="utf8")) if summary_file.exists() else None
    has_summary = len(docs)>1 and bool(summary)
    if not detail and not has_summary:
        open_drawing(docs[0][0])
    doc = next((d for d in docs if d[0]==state.get("selected_code")), docs[0])
    elapsed = duration(state.finished-timing[0]) if timing and "finished" in state else ""
    sidebar(docs, doc[0] if detail else None, has_summary, elapsed)
    result_header(root, detail)
    config = root/"drawing_config.json"
    if config.exists():
        unknown = [d["code"] for d in json.loads(config.read_text(encoding="utf8"))["drawings"] if not d["scale"]]
        if unknown:
            st.warning("축척 미확인으로 치수 환산과 측면 검출 생략 · " + ", ".join(unknown))
    for code, numbers, reason in data.get("skipped", []):
        names = [pages[int(i)][0] for i in numbers] if pages else [f"{i}쪽" for i in numbers]
        st.warning(f"분석하지 못한 도면 · {code} ({', '.join(dict.fromkeys(names))}) · {reason} 나머지 도면은 정상 분석했습니다.")
    if detail:
        evidence = root/"dimensions.json"
        marks = json.loads(evidence.read_text(encoding="utf8")) if evidence.exists() else []
        dimensions = {(m[0],m[1]):m for m in marks}
        membership = {}
        if summary:
            for g in summary["groups"]:
                for n,v in enumerate(g["variants"],1):
                    for i in v["items"]:
                        membership[i["code"],i["label"]]=f"공통 {g['id']}-{n} · 가공별 소계 {v['total']}개 · 형상 합계 {g['total']}개"
            for ref,item in individual_parts(summary["groups"],summary["excluded"]):
                membership[item["code"],item["label"]]=f"개별 {ref}"
        drawing(root, doc, data, pages, dimensions, membership)
    else:
        common_parts(root, docs, data, summary)
    state.last_page = "detail" if detail else "summary"
    st.caption(f"저장 위치 · {root}")


def request_analysis():
    st.session_state.pop("failure", None)
    st.session_state.running = True


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


def progress_display(started):
    bar = st.progress(0, text="분석 준비")
    info = st.empty()

    def update(percent, stage, detail="", last=None):
        now = time.monotonic()
        bar.progress(percent, text=f"{percent}%　{stage}")
        message = f"경과 {duration(now-started)}"
        if detail:
            message += f"　·　{detail}"
        if last and now-last >= 10:
            message += f"　·　마지막 진행 신호 {int(now-last)}초 전"
        if last and now-last >= 60:
            info.warning(f"{message}　분석 프로세스는 실행 중이며 새 진행 신호를 기다리고 있습니다.")
        else:
            info.caption(message)

    return update


def monitor(uploads, key):
    state = st.session_state
    started = state.job["started"] if "job" in state else time.monotonic()
    update = progress_display(started)
    try:
        if "job" not in state:
            pdf, pages = prepare_pdfs(uploads, update)
            state.job = launch(pdf, started, [pages[i][0] for i in sorted(pages)])
            state.job.update(key=key, pages=pages if len(uploads)>1 else None)
        job = state.job
        while True:
            root = poll(job)
            if root:
                state.result = (job["key"], root, job["pages"], started)
                state.finished = time.monotonic()
                for name in ("selected_code", "individual", "group_id", "single_id", "show_files", "pending_files", "last_page"):
                    state.pop(name, None)
                update(100,"분석 완료","결과 화면으로 이동합니다")
                break
            update(*job["event"], last=job["last"])
            time.sleep(.5)
    except (OSError, RuntimeError, ValueError) as error:
        job = state.get("job")
        stage = job["event"][1] if job else "PDF 준비 및 분석기 시작"
        log = job["log"] if job else None
        state.failure = (key, stage, str(error), log)
    state.pop("job", None)
    state.running = False
    if "failure" not in state:
        st.switch_page(SUMMARY)
    st.rerun()


def collect_uploads(key):
    state = st.session_state
    for upload in state[key]:
        digest = hashlib.sha256(upload.getbuffer()).hexdigest()
        state.pending_files.append((upload, digest))
    # Each drop adds to the list. A fresh input lets the user select a removed file again.
    state.input_number += 1


def upload_list(pending, active):
    with panel("file_title", horizontal=True, vertical_alignment="center"):
        st.html(f'<b>선택한 파일</b> <span>{len(pending)}</span>', width="stretch")
        expanded = st.session_state.get("show_files", False)
        if len(pending)>3:
            st.button("접기" if expanded else "전체 목록 보기", type="tertiary",
                      on_click=st.session_state.update, args=({"show_files": not expanded},))
    for n, (upload, _) in enumerate(pending if expanded else pending[:3]):
        with panel(f"filerow_{n}", horizontal=True, vertical_alignment="center"):
            st.html(f'<div class="bp-file"><small>{n+1:02d}</small><i class="bp-sheet"></i>'
                    f'<b>{esc(upload.name)}</b></div>', width="stretch")
            st.button("", icon=":material/close:", help=f"{upload.name} 삭제", key=f"remove_{n}",
                      type="tertiary", disabled=active, on_click=pending.pop, args=(n,))
    if len(pending)>3 and not expanded:
        st.button(f"외 {len(pending)-3}개 파일", key="more_files", type="tertiary",
                  icon=":material/expand_more:", icon_position="right", width="stretch",
                  on_click=st.session_state.update, args=({"show_files": True},))


def analysis_screen():
    state = st.session_state
    active = state.get("running", False)
    state.setdefault("input_number", 0)
    pending = state.setdefault("pending_files", [])
    st.html(f'<div class="bp-top">{LOGO}<b>도면 업로드</b></div>')
    with panel("upload_page"):
        st.html('<h1>도면 업로드</h1><div class="bp-lead">분석할 벡터 PDF를 선택하세요. 여러 파일을 선택하면 목록 순서대로 한 번에 분석합니다.</div>')
        with panel("upload_card"):
            widget = f"uploads_{state.input_number}"
            st.file_uploader("도면 PDF 선택", type=["pdf"], accept_multiple_files=True,
                             label_visibility="collapsed", key=widget, disabled=active,
                             on_change=collect_uploads, args=(widget,))
            if pending:
                upload_list(pending, active)
            key = tuple((u.name, digest) for u, digest in pending)
            duplicate = len({digest for _, digest in key}) != len(key)
            if duplicate:
                st.warning("내용이 동일한 PDF가 있습니다. 중복 파일을 제거해 주세요.")
            with panel("start_row", horizontal=True, vertical_alignment="center"):
                notice = "원본과 병합본" if len(pending)>1 else "원본"
                st.html(f'<div class="bp-notice">ⓘ　분석을 시작하면 이 PC에 {notice}이 저장됩니다.</div>', width="stretch")
                st.button("분석 시작", type="primary", key="start_analysis",
                          icon=":material/arrow_forward:", icon_position="right",
                          disabled=active or not pending or duplicate, on_click=request_analysis)
            if active:
                monitor([upload for upload,_ in pending], key)
            if "failure" in state and state.failure[0]==key:
                _,stage,message,log=state.failure
                st.error(f"{stage} 단계에서 분석이 중단됐습니다. {message}")
                if log:
                    st.caption(f"실행 기록 · {log}")
        if "result" in state and not active:
            files, root, *_ = state.result
            source = root/"bom_data.json"
            if source.is_file():
                data = json.loads(source.read_text(encoding="utf8"))
                counts = f"도면 {len(data['docs'])}개　 ·　 부품 후보 {len(data['rows'])}종"
                summary = root/"part_groups.json"
                if summary.is_file():
                    counts += f"　 ·　 공통 형상 {len(json.loads(summary.read_text(encoding='utf8'))['groups'])}종"
                with panel("recent", horizontal=True, vertical_alignment="center"):
                    st.html(f'<div class="bp-recent"><b>최근 분석</b><small>{counts}</small></div>', width="stretch")
                    if st.button("직전 결과 보기", icon=":material/grid_view:"):
                        st.switch_page(DETAIL if state.get("last_page") == "detail" else SUMMARY)


def summary_screen():
    results(False)


def detail_screen():
    results(True)


UPLOAD = st.Page(analysis_screen, title="도면 업로드", default=True)
SUMMARY = st.Page(summary_screen, title="공통 부품 총집계", url_path="summary")
DETAIL = st.Page(detail_screen, title="도면 상세", url_path="drawing")
page = st.navigation([UPLOAD, SUMMARY, DETAIL], position="hidden")
st.html(BASE / "dashboard.css")
page.run()
