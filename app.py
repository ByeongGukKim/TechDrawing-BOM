"""Local drawing review dashboard."""
import base64
import hashlib
import io
import json
import time

import pymupdf as fitz
import streamlit as st
from PIL import Image
from run_local import BASE
from analysis_job import launch, poll
from map_viewer import show_map
from review_book import individual_parts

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


def preview(path, height, label, *, uniform=False, width="stretch", vector=False):
    if path.suffix == ".pdf":
        image = map_preview(str(path)) if vector else raster_preview(str(path),height,uniform,width)
        if vector:
            show_map(image, key=f"viewer_{path.parent.parent.name}_{path.parent.name}_{path.stem}")
        else:
            st.image(image,width=width)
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


def part_list(root, parts, pages, dimensions, membership):
    st.markdown("#### 부품별 구성")
    st.caption("치수는 가로 × 세로 순서입니다. ‘—’는 미확인입니다. 이미지 보기에서 부품 PDF와 검토 메모를 확인할 수 있습니다.")
    layout=[2.15,.85,1.55,2.25,1.25,1.3,1.2]
    with st.container(border=True):
        headers=st.columns(layout,vertical_alignment="center")
        for cell,title in zip(headers,["부품","수량","기재 치수 (mm)","가공 지시 후보","집계 PDF 번호","이미지","규격 근거"]):
            cell.caption(title)
        for row in parts:
            code,label,qty=row[0],row[2],row[5]
            mark=dimensions.get((code,label))
            group=membership.get((code,label))
            part,count,size,note,common,view,file=st.columns(layout,vertical_alignment="center")
            part.markdown(f"**{label}**　{row[3]}")
            count.markdown(f"**{qty}개**" if isinstance(qty,int) else f"미확정 ({row[10]}곳)")
            if mark:
                w,h=mark[3:5]
                size.markdown(f"{w or '—'} × {h or '—'}",help=f"PDF {mark[2]}쪽 · {mark[5]}")
            else:
                size.write("—")
            note.write(mark[7] if mark and len(mark)>7 and mark[7] else "—")
            common.markdown(group.split(" · ")[0].removeprefix("공통 ") if group else "—",help=group)
            if view.button("이미지 보기",key=f"part_{root.name}_{code}_{label}",width="stretch"):
                part_dialog(root,row,mark,pages,group)
            if mark:
                path=root/mark[6]
                file.download_button("치수 PDF",path.read_bytes,file_name=f"{code}_{path.name}",
                                     mime="application/pdf",key=str(path),on_click="ignore",width="stretch")
            else:
                file.button("치수 PDF",key=f"no_dim_{root.name}_{code}_{label}",disabled=True,
                            help="연결된 기재 치수가 없습니다.",width="stretch")


def drawing(root, doc, rows, pages, dimensions, membership):
    code, name = doc[:2]
    parts = [r for r in rows if r[0] == code]
    qty = sum(r[10] for r in parts)
    heading,download=st.columns([4,1.5],vertical_alignment="center")
    heading.subheader(f"{name} · {code}")
    report_path=root/"reports"/f"{code}.pdf"
    if report_path.is_file():
        download.download_button("도면 개별 부품 PDF",report_path.read_bytes,file_name=report_path.name,
                                 mime="application/pdf",key=f"report_{root.name}_{code}",
                                 type="primary",width="stretch",on_click="ignore",
                                 help="원본 도면과 위치도 뒤에 추출한 부품 PDF를 한 부품씩 그대로 붙여 저장합니다.")
    st.caption(f"PDF {doc[2]}쪽   /   대표 {doc[6]}쪽   /   후보 {len(parts)}종   /   검출 위치 {qty}개")
    if pages:
        sources = [pages[int(i)] for i in str(doc[2]).split(",")]
        st.text("원본 파일  " + " · ".join(f"{name} ({n}쪽)" for name, n in sources))
    st.markdown("#### 부품 위치도")
    preview(root/doc[7],800,"위치도 PDF",vector=True)
    part_list(root,parts,pages,dimensions,membership)
    panel=st.expander("원본 도면 보기",key=f"original_{root.name}_{code}",on_change="rerun")
    if panel.open:
        with panel:
            for path in sorted((root/code).glob("full_page*.*")):
                preview(path,900,f"{path.stem} PDF")


def choose_drawing(key, code):
    if code is None:
        st.session_state[key+"_last"] = st.session_state[key]
    st.session_state[key] = code


def drawing_navigation(root, docs, has_summary):
    if len(docs)==1:
        return docs[0]
    key="drawing_select_"+root.name
    codes=[d[0] for d in docs]
    labels={d[0]:f"{n} / {len(docs)}　{d[0]} · {d[1]}" for n,d in enumerate(docs,1)}
    columns=st.columns([6,1.2,1.2,1.9] if has_summary else [6,1.2,1.2],vertical_alignment="center")
    if key not in st.session_state and st.session_state.get("resume_drawing") in codes:
        st.session_state[key]=st.session_state.resume_drawing
    selected=columns[0].selectbox(
        "도면번호 또는 품명으로 검색",codes,format_func=labels.get,key=key,
        index=None if has_summary else 0,placeholder="도면번호 또는 품명으로 검색",
        label_visibility="collapsed",
    )
    # Clearing the search returns to the overview, or the first drawing if no overview exists.
    if selected is None and not has_summary:
        selected=codes[0]
    index=codes.index(selected) if selected else -1
    for column,caption,target in [(columns[1],"← 이전",index-1),(columns[2],"다음 →",index+1)]:
        enabled=0<=target<len(codes)
        column.button(caption,key=key+caption,width="stretch",disabled=not enabled,
                      on_click=choose_drawing,args=(key,codes[target] if enabled else None))
    if has_summary:
        back=st.session_state.get(key+"_last") or codes[0]
        columns[3].button("공통 총집계" if selected else ("도면 돌아가기" if key+"_last" in st.session_state else "첫 도면 보기"),
                          key=key+"_switch",width="stretch",on_click=choose_drawing,
                          args=(key,None if selected else back))
    st.session_state.resume_drawing=selected
    return docs[index] if selected else None


def common_parts(root, summary):
    groups=summary["groups"]
    singles = list(individual_parts(groups, summary["excluded"]))
    st.subheader("공통 부품 총집계")
    st.caption(f"부품 집계 PDF에는 공통 {len(groups)}그룹과 개별 부품 {len(singles)}건이 들어 있습니다. 대표·개별 부품은 추출본 한 장씩, 공통 그룹의 나머지 부품은 다음 비교 페이지에 표시합니다.")
    st.caption("서로 다른 도면의 대표 형상을 회전해 외곽과 구멍 배치를 비교했습니다. 형상 합계에는 가공 조건이 다른 후보도 포함됩니다.")
    if groups:
        cols=st.columns(3)
        cols[0].metric("공통 형상",f"{len(groups)}종")
        cols[1].metric("공통 형상 수량",f"{sum(g['total'] for g in groups):,}개")
        cols[2].metric("가공별 구분",f"{sum(len(g['variants']) for g in groups)}개")
        table=[{"그룹":g["id"],"치수 (mm)":g["size"],"도면 수":g["drawings"],
                "형상 합계":g["total"],"가공 구분":len(g["variants"]),
                "치수 근거":"환산 포함" if g["estimated"] else "기재 치수"} for g in groups]
        st.write("행을 선택하면 아래에서 도면별 형상과 가공별 소계를 비교할 수 있습니다.")
        event=st.dataframe(table,hide_index=True,width="stretch",selection_mode="single-row",
                           on_select="rerun",key="common_table_"+root.name)
        selection=event.selection.rows
        group=groups[selection[0] if selection else 0]
        st.subheader(f"{group['id']}　{group['size']} mm　·　{group['total']}개")
        if group["estimated"]:
            st.caption("‘약’은 축척 환산값입니다. 기재 치수가 없는 방향은 최대 1.5 mm 오차를 허용했습니다.")
        st.caption("아래 소계는 형상 합계에 이미 포함됩니다. 가공 미확인 항목과 재질·두께는 원본에서 확인하세요.")
        for n,v in enumerate(group["variants"],1):
            st.markdown(f"**{group['id']}-{n}　{v['note']}**　:blue[소계 {v['total']}개]")
            for index,item in enumerate(v["items"]):
                if index%3==0:
                    columns=st.columns(3)
                with columns[index%3].container(border=True):
                    st.markdown(f"**{item['code']} · {item['label']}**　{item['qty']}개")
                    st.caption(item["name"])
                    st.button("도면 위치도 보기",key=f"jump_{root.name}_{item['code']}_{item['label']}",
                              on_click=choose_drawing,args=("drawing_select_"+root.name,item["code"]))
                    with st.container(horizontal_alignment="center"):
                        preview(root/item["path"],490,"부품 PDF",uniform=True,width=200)
                    st.caption(item["size"]+" mm"+(f" · 비교 시 {item['rotation']}° 회전" if item["rotation"] else ""))
                    if item["evidence"]:
                        file=root/item["evidence"]
                        st.download_button("치수 PDF",file.read_bytes,file_name=item["code"]+"_"+file.name,
                                           mime="application/pdf",key=str(file),on_click="ignore")
        st.divider()
    else:
        st.info("서로 다른 도면에서 치수와 대표 형상이 함께 일치하는 후보가 없습니다.")
    with st.expander(f"개별 부품 {len(singles)}건 · 부품 집계 PDF 수록"):
        if singles:
            st.dataframe([{"PDF 번호":ref,"도면번호":i["code"],"부품":i["label"],"치수":i.get("size","미확인"),
                           "수량":str(i["qty"]),"사유":i["reason"]} for ref,i in singles],
                         hide_index=True,width="stretch")


def results(root, pages=None):
    data = json.loads((root / "bom_data.json").read_text(encoding="utf-8"))
    docs = data["docs"]
    evidence = root / "dimensions.json"
    dimensions = {(r[0], r[1]): r for r in json.loads(evidence.read_text(encoding="utf8"))} if evidence.exists() else {}
    heading, comparison, excel = st.columns([4, 1.3, 1],vertical_alignment="center")
    heading.title("분석 결과")
    for col, path, label in [(comparison, root / "reports" / "BOM_common.pdf", "부품 집계 PDF"),
                             (excel, root / "BOM_통합분석.xlsx", "Excel 저장")]:
        if path.is_file():
            col.download_button(label, path.read_bytes, file_name=path.name, width="stretch",
                                mime="application/pdf" if path.suffix==".pdf" else None, on_click="ignore")
    st.caption(f"도면 {len(docs)}개　·　부품 후보 {len(data['rows'])}종　·　기재 치수 발췌 {len(dimensions)}종")
    config = root / "drawing_config.json"
    if config.exists():
        unknown = [d["code"] for d in json.loads(config.read_text(encoding="utf-8"))["drawings"] if not d["scale"]]
        if unknown:
            st.warning("축척 미확인으로 치수 환산과 측면 검출 생략 · " + ", ".join(unknown))
    summary_file=root/"part_groups.json"
    summary=json.loads(summary_file.read_text(encoding="utf8")) if summary_file.exists() else None
    membership={}
    if summary:
        for g in summary["groups"]:
            for n,v in enumerate(g["variants"],1):
                for i in v["items"]:
                    membership[i["code"],i["label"]]=f"공통 {g['id']}-{n} · 가공별 소계 {v['total']}개 · 형상 합계 {g['total']}개"
        for ref,item in individual_parts(summary["groups"],summary["excluded"]):
            membership[item["code"],item["label"]]=f"개별 {ref}"
    if len(docs)>1:
        with st.expander(f"도면별 부품 PDF 다운로드 · {len(docs)}개"):
            st.caption("원본 도면과 위치도 뒤에 부품별 추출 PDF를 한 장씩 붙였습니다. CAD로 가져올 때는 기재 치수와 축척을 확인하세요.")
            for doc in docs:
                code,name=doc[:2]
                path=root/"reports"/f"{code}.pdf"
                if path.is_file():
                    st.download_button(f"{code} · {name}",path.read_bytes,file_name=path.name,
                                       mime="application/pdf",key=f"list_{root.name}_{code}",
                                       on_click="ignore",width="stretch")
    doc=drawing_navigation(root,docs,bool(summary))
    if doc is None:
        common_parts(root,summary)
    else:
        drawing(root,doc,data["rows"],pages,dimensions,membership)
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
            state.job = launch(pdf, started)
            state.job.update(key=key, pages=pages if len(uploads)>1 else None)
        job = state.job
        while True:
            root = poll(job)
            if root:
                state.result = (job["key"], root, job["pages"], started)
                state.finished = time.monotonic()
                state.pop("resume_drawing",None)
                state.screen = "results"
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
    st.rerun()


def show_screen(screen):
    st.session_state.screen=screen


def analysis_screen():
    state=st.session_state
    active=state.get("running",False)
    st.title("도면 부품 분석")
    st.write("PDF를 여러 개 선택하면 표시된 순서대로 합쳐 분석하고 결과 화면을 엽니다.")
    uploads=st.file_uploader("벡터 도면 PDF 선택",type=["pdf"],accept_multiple_files=True,disabled=active)
    key=tuple((u.name,hashlib.sha256(u.getbuffer()).hexdigest()) for u in uploads)
    duplicate=len({digest for _,digest in key})!=len(key)
    if duplicate:
        st.warning("내용이 동일한 PDF가 있습니다. 중복 파일을 제거해 주세요.")
    if len(uploads)>1:
        st.caption(f"PDF {len(uploads)}개 · 같은 도면번호는 대표 페이지에서만 수량을 집계합니다. 페이지 번호는 병합본 기준입니다.")
    st.button("분석 시작",type="primary",disabled=active or not uploads or duplicate,on_click=request_analysis)
    if active:
        monitor(uploads,key)
    if "failure" in state and state.failure[0]==key:
        _,stage,message,log=state.failure
        st.error(f"{stage} 단계에서 분석이 중단됐습니다. {message}")
        if log:
            st.caption(f"실행 기록 · {log}")
    if "result" in state and not active:
        files,root,*_=state.result
        with st.container(border=True):
            description,action=st.columns([4,1],vertical_alignment="center")
            description.markdown("**최근 분석**")
            description.caption(f"PDF {len(files)}개 · {root.name}")
            action.button("직전 결과 보기",on_click=show_screen,args=("results",),width="stretch")


def result_screen():
    files,root,pages,*timing=st.session_state.result
    back,info=st.columns([1,5],vertical_alignment="center")
    back.button("← 새 분석",on_click=show_screen,args=("analysis",),width="stretch")
    elapsed=""
    if timing and "finished" in st.session_state:
        elapsed=f"　·　소요 시간 {duration(st.session_state.finished-timing[0])}"
    info.caption(f"PDF {len(files)}개 분석 완료{elapsed}")
    if not (root/"bom_data.json").is_file():
        st.warning("저장된 분석 결과를 찾을 수 없습니다. 새 분석에서 PDF를 다시 선택하세요.")
        return
    results(root,pages)


st.caption("BP   /   BOM ANALYZER")
state=st.session_state
if "result" in state and state.get("screen","results")=="results" and not state.get("running"):
    result_screen()
else:
    analysis_screen()
