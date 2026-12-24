"""Streamlit entry point for the optional 3D review workflow."""

import base64
import subprocess

import pymupdf as fitz
import streamlit as st

from . import (
    checks,
    coverage,
    evidence,
    families,
    general,
    geometry,
    outputs,
    profiles,
    providers,
    review,
)

viewer = st.components.v2.component("bp_assembly", **outputs.viewer_assets())


@st.cache_data(max_entries=12, show_spinner=False)
def extract(path, config, thickness, groups, heights=None):
    """Read the representative page and its companion sheets with one common engine."""
    others = sorted(path.parent.glob("full_page_p*.pdf"))
    with fitz.open(path) as pdf:
        page = pdf[0]
        view = profiles.projection(page, config)
        holes = profiles.hole_boxes(page, config)
        info = evidence.annotations(page)
        if thickness and view:
            return profiles.flat_plate(view, thickness, holes), view, len(holes), info, {}
        documents = [fitz.open(p) for p in others]
        try:
            parts, report = general.reconstruct(
                [page, *(d[0] for d in documents)], config, groups, heights
            )
        finally:
            for d in documents:
                d.close()
        # The common engine cannot see sheet metal walls of a fully hollow duct.
        sheet = profiles.duct(page, config)
        if sheet:
            parts = sheet
            report.update(reason="", notes=["속이 빈 판금 덕트 해석을 사용했습니다."], status={})
        return parts, view, len(holes), info, report


@st.cache_data(max_entries=12, show_spinner="솔리드와 이음부를 계산하고 있습니다.")
def compute(parts, view, groups, sides=None):
    models, edges, clashes = geometry.build(parts)
    overlay = geometry.compare(models, view) if view else None
    metrics = checks.compare(models, view, groups, parts)
    if metrics and sides:
        metrics["depth"] = checks.depth(models, sides)
        metrics["coverage"] = coverage.missing(models, sides, metrics["depth"]["shift"], parts)
    return models, edges, clashes, overlay, metrics


@st.cache_data(max_entries=24, show_spinner=False)
def combine(parts, grouping, _models):
    """The solids follow from the parts, so they need not be hashed on every rerun."""
    return outputs.combine(_models, grouping, parts)


@st.cache_data(max_entries=400, show_spinner=False)
def drawing_image(path, modified, clip):
    data = families.render(path, clip)
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii") if data else None


def add_images(models, root, code, data, groups, view, aligned):
    """Link each kind of part to its 2D excerpt, or to the same area of the front view."""
    paths = {r[2]: root / r[7] for r in data["rows"] if r[0] == code}
    files = {g["boxes"][0][0]: paths[g["label"]] for g in groups if g["label"] in paths}
    chosen = families.excerpts(models, view, aligned, files)
    page = root / code / "full_page.pdf"
    result = []
    members = {m["kind"]: ids for m, _, ids in outputs.by_kind(models)}
    for m in models:
        path, clip = chosen.get(m["kind"], (None, None))
        path = path or page
        usable = m["kind"] in chosen and path.is_file()
        image = drawing_image(path, path.stat().st_mtime_ns, clip) if usable else None
        result.append(dict(m, image=image, members=members[m["kind"]]))
    return result


def signature(parts):
    """Saved reviews stay valid, because hole marks only serve the grouping."""
    return [{k: v for k, v in p.items() if k != "marks"} for p in parts]


def verdict(result, parts):
    _models, _edges, clashes, overlay, metrics = result
    return checks.gate(metrics, overlay[0] if overlay else None, clashes, parts)


def heights_panel(parts, path, key):
    """Heights without evidence are entered once per family and stored with the drawing."""
    families = {}
    for p in parts:
        if (
            p["plane"] == "XY"
            and p["id"] != "BASE"
            and p.get("status") in ("unknown", "assumed", "entered")
        ):
            families.setdefault(p["group"], p)
    if not families:
        return
    stored = review.load(path, {})
    open_now = any(p["status"] == "unknown" for p in families.values())
    with st.expander(f"높이 확인 · {len(families)}개 유형", expanded=open_now):
        st.caption(
            "도면에서 높이를 확정하지 못한 유형입니다. 원본 치수를 입력하면 같은 유형 전체에 적용합니다."
        )
        with st.form(key + "_heights", border=False):
            values = {}
            for label, p in families.items():
                state = general.STATUS.get(p["status"], "입력값")
                values[label] = st.number_input(
                    f"{label}　{p['name']}　·　{state} {p['length']:g} mm",
                    min_value=0.1,
                    max_value=10000.0,
                    value=stored.get(label),
                    placeholder=f"{p['length']:g}",
                    key=f"{key}_height_{label}",
                )
            if st.form_submit_button("높이 적용"):
                review.save(path, {k: v for k, v in values.items() if v})
                st.rerun()


@st.cache_data(max_entries=40, show_spinner=False)
def missing_image(path, modified, row):
    return coverage.picture(path, row)


def coverage_panel(root, code, metrics):
    """Show where the drawing has material that the model lacks."""
    rows = metrics.get("coverage")
    if not rows:
        return
    pages = [root / code / "full_page.pdf", *sorted((root / code).glob("full_page_p*.pdf"))]
    with st.expander(f"도면에만 있는 형상 위치 · {coverage.count(rows)}곳", expanded=True):
        st.caption(
            "빨간 테두리는 측면도·평면도·단면도에는 그려져 있지만 3D 모델에 없는 부분입니다. "
            "부품이 빠졌거나 높이가 잘못됐을 수 있습니다."
        )
        for row in rows:
            path = pages[row["page"] - 1]
            name = "평면 방향 뷰" if row["axis"] == "X" else "측면 방향 뷰"
            st.text(
                f"{row['page']}쪽 {name}　·　"
                + ", ".join(f"높이 {b:g}~{d:g} mm (폭 {c - a:.0f})" for a, b, c, d in row["spots"][:6])
            )
            st.image(missing_image(path, path.stat().st_mtime_ns, row), width="content")


def quality_panel(reasons, report):
    counts = report.get("status") or {}
    if reasons:
        st.warning("검토 필요　·　" + "　·　".join(reasons))
    elif counts.get("assumed"):
        st.warning(
            f"자동 검증 기준은 통과했지만 높이를 가정한 부품이 {counts['assumed']}개 있습니다. "
            "높이 확인에서 원본 치수를 입력하세요."
        )
    else:
        st.success("자동 검증 기준을 통과했습니다. 부품 분리와 용접 여부는 원본에서 확인하세요.")
    if counts:
        st.caption(
            "높이 근거　"
            + "　·　".join(
                f"{label} {counts[k]}개"
                for k, label in {**general.STATUS, "entered": "사용자 입력"}.items()
                if counts.get(k)
            )
        )
    for note in report.get("notes", []):
        st.caption("참고　" + note)


def agent_panel(path, folder, parts, edges, groups, key, info, metrics, view, sides):
    report = review.load(folder / "review.json")
    preferred = providers.preferred()
    if (
        preferred == providers.API
        and st.session_state.get(key + "_api_failed")
        and st.checkbox("이번 검토는 Codex CLI로 다시 시도", key=key + "_retry")
    ):
        preferred = providers.CLI
    label = "부품 및 이음부 AI 검토" if parts else "AI로 3D 부품 후보 생성"
    with st.expander(f"{label}　·　{preferred}", expanded=not parts):
        st.caption(
            "실행 시 대표 페이지 1장(표제란 포함), 상세·용접 확대 이미지 최대 4장, 검출 위치·수량·가공 지시와 치수 요약을 "
            "OpenAI로 전송합니다. API는 별도 과금, CLI는 ChatGPT 사용 한도가 적용됩니다. "
            "동일 요청은 이 PC의 캐시를 사용합니다."
        )
        if st.button(label, key=key + "_request", icon=":material/auto_awesome:"):
            with st.spinner(f"{preferred}에서 단면도와 부품 구성을 대조하고 있습니다."):
                try:

                    def packet():
                        return review.prepare(
                            path, parts, edges, [], groups=groups, info=info, checks=metrics
                        )

                    report = review.review(
                        folder.parents[2],
                        preferred,
                        packet,
                        parts,
                        code=path.parent.name,
                        check=lambda proposed: verdict(
                            compute(proposed, view, groups, sides), proposed
                        ),
                        target=folder / "review.json",
                    )
                except (
                    ValueError,
                    OSError,
                    RuntimeError,
                    KeyError,
                    TypeError,
                    subprocess.TimeoutExpired,
                ) as exc:
                    if preferred == providers.API:
                        st.session_state[key + "_api_failed"] = True
                        if not st.session_state.get(key + "_notice"):
                            st.session_state[key + "_notice"] = str(exc)
                            st.rerun()
                    st.error(f"검토 실패 · {exc}　기록은 분석 폴더의 ai_review.jsonl에서 확인하세요.")
        notice = st.session_state.pop(key + "_notice", None)
        if notice:
            st.error(f"API 검토 실패 · {notice}")
    if report:
        usage = report["usage"]
        amount = " · ".join(
            f"{name} {usage[field]:,} 토큰"
            for field, name in (("input_tokens", "입력"), ("output_tokens", "출력"))
            if field in usage
        )
        st.caption(
            f"저장된 검토 · {report['provider']} · {amount or '사용량 미제공'} · 이음부 제안은 직접 적용해야 반영됩니다."
        )
        if not parts and not report["answer"].get("parts"):
            st.warning("AI가 복원할 부품 후보를 찾지 못했습니다. 다시 요청하면 새로 검토합니다.")
        for issue in report["answer"]["issues"]:
            st.text("검토 필요　" + issue)
        return report["answer"]
    return {}


def evidence_panel(groups, info, answer, metrics):
    welds = [w for w in info["welds"] if not w["general"]]
    verdicts = {r["label"]: r for r in answer.get("families", [])}
    with st.expander(f"2D 검출 근거 · {len(groups)}개 유형　|　개별 용접 지시 {len(welds)}곳"):
        for w in info["welds"]:
            name = (
                "일반 지시"
                if w["general"]
                else ("DETAIL " + w["detail"] + " 부근" if w["detail"] else "용접 지시")
            )
            st.text(" · ".join([name, *w["near"], w["text"]]))
        st.caption(
            "상세도 문자는 인접 위치로 연결했습니다. 유형별 가공 지시는 형상 후보의 대표 근거입니다."
        )
        rows = []
        for g in groups:
            v = verdicts.get(g["label"], {})
            rows.append(
                {
                    "유형": g["label"],
                    "위치 수": len(g["boxes"]),
                    "기재 치수": " × ".join(str(x or "—") for x in g["marked"]),
                    "가공 지시": g["machining"],
                    "AI 제안": review.VERDICTS.get(v.get("verdict"), "—"),
                    "근거": v.get("evidence", ""),
                }
            )
        st.dataframe(rows, hide_index=True, width="stretch")
        if metrics.get("missed"):
            st.text("대응 형상 미확인　" + ", ".join(metrics["missed"]))
        if (
            welds
            and answer
            and not any(j["kind"] == "WELD" for j in answer["joints"])
            and not any(v["verdict"] == "WELD" for v in verdicts.values())
        ):
            st.warning("도면에 개별 용접 지시가 있지만 AI가 용접 후보를 보고하지 않았습니다.")


def decisions(parts, edges, answer, folder, key):
    names = {p["id"]: p["name"] for p in parts}
    suggestions = {
        tuple(sorted([j["a"], j["b"]])): j
        for j in answer.get("joints", [])
        if j["a"] in names and j["b"] in names
    }
    path = folder / "decisions.json"
    stored = review.load(path, {})
    choices = stored.get("choices", {})
    pairs = [tuple(sorted(p)) for p in edges]
    for pair in suggestions.keys() - set(pairs):
        st.text(f"접촉 미확인 · {' / '.join(pair)} · {suggestions[pair]['evidence']}")
    labels = {
        "UNKNOWN": "미확정 · 분리 유지",
        "WELD": "용접 · 분리",
        "FASTENED": "체결 · 분리",
        "BEND": "절곡 · 병합",
        "CONTINUOUS": "일체 · 병합",
    }

    def title(pair):
        return " ↔ ".join(f"{i} {names[i]}" for i in pair)

    pairs.sort(key=lambda pair: pair not in suggestions)
    if pairs:
        with st.expander(f"이음부 판단 · {len(pairs)}개 후보", expanded=True):
            st.caption("모델의 접촉 부위입니다. 절곡·일체로 지정한 부품은 함께 움직입니다.")
            pair = st.selectbox("연결 부위", pairs, format_func=title, key=key + "_pair")
            token = "/".join(pair)
            if pair in suggestions:
                item = suggestions[pair]
                st.text("AI 제안 · " + review.JOINTS[item["kind"]] + "　" + item["evidence"])
            else:
                st.caption("원본에서 용접 기호와 절곡 여부를 확인하세요.")
            current = choices.get(token, "UNKNOWN")
            picked = st.radio(
                "판단",
                list(labels),
                format_func=labels.get,
                index=list(labels).index(current),
                key=key + "_" + token,
                horizontal=True,
                label_visibility="collapsed",
            )
            if picked != current:
                choices[token] = picked
                stored = {"choices": choices, "confirmed": False}
                review.save(path, stored)
            if any(v != "UNKNOWN" for v in choices.values()):
                st.caption(
                    "　·　".join(
                        f"{k} {review.JOINTS[v]}" for k, v in choices.items() if v != "UNKNOWN"
                    )
                )
    joined = [k.split("/") for k, v in choices.items() if v in ("BEND", "CONTINUOUS")]
    grouping = review.groups(parts, joined)
    for k, v in choices.items():
        if v in ("WELD", "FASTENED") and any(set(k.split("/")) <= set(g) for g in grouping):
            st.warning(f"{k} 부위가 다른 경로로 병합됐습니다. 이음부 판단을 다시 확인하세요.")
            return None, False
    return grouping, stored.get("confirmed", False)


def downloads(folder, code, key, parts, grouping, models, confirmed):
    status = "사용자 확인" if confirmed else "분할 가설"
    kinds = outputs.by_kind(models)
    st.markdown(f"#### 용접 전 구성 {len(kinds)}종 {len(models)}개　·　{status}")
    st.dataframe(
        [
            {
                "도면 이미지": m["image"],
                "품번": m["code"],
                "부품명": m["name"],
                "수량": quantity,
                "외곽 X × Y × Z (mm)": m["size"],
                "구성 번호": members,
            }
            for m, quantity, members in kinds
        ],
        hide_index=True,
        width="stretch",
        height="content",
        row_height=76,
        column_config={
            "도면 이미지": st.column_config.ImageColumn(width=220, help="두 번 누르면 크게 봅니다."),
            "품번": st.column_config.TextColumn(width=70),
            "수량": st.column_config.NumberColumn(width=60),
        },
    )
    st.caption(
        "치수와 형상, 정면에 보이는 작은 구멍의 배치가 같은 부품을 한 품번으로 묶었습니다. "
        "도면 이미지는 묶음의 대표 위치이며, 두 번 누르면 크게 볼 수 있습니다."
    )
    st.caption(
        "완성품 1개 기준입니다. 검토용 3D 치수는 절곡 전 전개 치수와 다를 수 있습니다. "
        "기존 2D 집계와 내보내기는 유지됩니다."
    )
    state_path = folder / "decisions.json"
    if st.button("구성 확인 저장" if not confirmed else "확인 취소", key=key + "_confirm"):
        state = review.load(state_path, {})
        state.update(confirmed=not confirmed, groups=grouping, parts=parts)
        review.save(state_path, state)
        st.rerun()
    prefix = code + "_preweld_" + ("reviewed" if confirmed else "draft")
    with st.container(horizontal=True):
        st.download_button(
            "3D 보기 HTML",
            lambda: outputs.standalone(models, code, status),
            prefix + ".html",
            mime="text/html",
            on_click="ignore",
            key=key + "_html",
        )
        st.download_button(
            "구성 Excel",
            outputs.workbook(models, status),
            prefix + ".xlsx",
            on_click="ignore",
            key=key + "_xls",
        )
        st.download_button(
            "부품별 투영 PDF",
            lambda: outputs.projections(models),
            prefix + ".pdf",
            mime="application/pdf",
            on_click="ignore",
            key=key + "_pdf",
        )
        geom_id = review.fingerprint(grouping)
        step_path = folder / (geom_id + ".step")
        if not step_path.exists() and st.button("STEP 생성", key=key + "_build"):
            step_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                step_path.write_bytes(geometry.step_bytes(parts, grouping))
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
        if step_path.is_file():
            st.download_button(
                "STEP 다운로드",
                step_path.read_bytes,
                prefix + ".step",
                on_click="ignore",
                key=key + "_step",
            )


def show_assembly(root, code, dimensions):
    try:
        _show(root, code, dimensions)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError, OverflowError) as exc:
        st.error(f"3D 형상을 처리하지 못했습니다. {exc}")
        st.caption("부품 위치도와 원본 도면은 그대로 이용할 수 있습니다.")


def _show(root, code, dimensions):
    config = review.load(root / "drawing_config.json", {})
    setting = next((d for d in config.get("drawings", []) if d["code"] == code), {})
    path = root / code / "full_page.pdf"
    base_key = "assembly_" + review.fingerprint([root.name, code])[:16]
    data = review.load(root / "bom_data.json")
    groups = evidence.collect(data, code, setting, dimensions)
    heights_path = root / code / "assembly" / "heights.json"
    heights = review.load(heights_path, {})
    parts, view, count, info, report = extract(path, setting, None, groups, heights)
    sides = report.get("profiles")
    local = None
    if parts:
        try:
            local = compute(parts, view, groups, sides)
        except (ValueError, RuntimeError):
            # One faulty shape must not hide all the others.
            parts, lost = geometry.salvage(parts)
            report = dict(report, notes=[*report.get("notes", []), *lost])
            local = compute(parts, view, groups, sides) if parts else None
    if not parts:
        reason = report.get("reason") or "형상으로 만들 수 있는 닫힌 윤곽이 없습니다."
        st.info(f"자동 복원하지 못했습니다. {reason} AI로 구조를 제안받을 수 있습니다.")
        if view and st.checkbox("평판 한 장으로 검토", key=base_key + "_flat"):
            thickness = st.number_input(
                "소재 두께 (mm)",
                min_value=0.01,
                max_value=10000.0,
                value=None,
                key=base_key + "_thickness",
            )
            if thickness:
                parts, view, count, info, report = extract(path, setting, thickness, groups)
                local = compute(parts, view, groups)
    if count:
        st.caption(
            f"관통홀 {count}곳은 수량에서 제외했습니다. 도면의 지름과 THRU 표기 개수를 대조했습니다."
        )
    sig = review.fingerprint([signature(parts), groups, "evidence-v4"])
    folder = root / code / "assembly" / sig
    key = base_key + sig[:12]
    answer = agent_panel(
        path,
        folder,
        parts,
        local[1] if local else [],
        groups,
        key,
        info,
        local[4] if local else {},
        view,
        sides,
    )
    if not parts:
        parts = answer.get("parts", [])
        if not parts:
            evidence_panel(groups, info, answer, {})
            return
        sig = review.fingerprint(parts)
        folder = folder / sig
        key += sig[:12]
    if local:
        heights_panel(parts, heights_path, base_key)
    if any(p.get("group") for p in parts):
        st.caption(
            "본판과 반복 형상을 분리한 가설입니다. 부착판이 일체 가공인지, 별도 용접인지 원본과 대조하세요."
        )
        types = {p["group"]: p["name"] for p in parts if p.get("group") and p["id"] != "BASE"}
        omit = st.multiselect(
            "가공 형상으로 보고 부품에서 제외할 유형",
            list(types),
            format_func=lambda k: f"{k} {types[k]}",
            key=key + "_omit",
            placeholder="선택 시 해당 유형 전체를 검토용 구성에서 제외",
        )
        if omit:
            parts = [p for p in parts if p["id"] == "BASE" or p.get("group") not in omit]
            sig = review.fingerprint(signature(parts))
            folder = folder / sig
            key += sig[:12]
            local = None
    result = local or compute(parts, view, groups, sides)
    models, edges, clashes, overlay, metrics = result
    quality_panel(verdict(result, parts), report)
    coverage_panel(root, code, metrics)
    st.caption("분할 가설 · 탭과 일부 천공, 용접 비드, 절곡 반경 및 가공 여유는 생략했습니다.")
    if metrics:
        total = metrics["total"]
        stroke = metrics["stroke"]
        score = metrics.get("depth", {}).get("score")
        st.caption(
            f"검출 위치 대응 {total - len(metrics['missed'])}/{total}곳　·　내부선 일치 {str(stroke) + '%' if stroke is not None else '계산 불가'}　·　측면 높이 일치 {str(score) + '%' if score is not None else '계산 불가'}　·　제작 수량과 별개입니다."
        )
    evidence_panel(groups, info, answer, metrics)
    if clashes:
        for a, b, amount in clashes:
            st.warning(f"{a} / {b} 형상 겹침 {amount} mm³ · 원본을 확인하세요.")
    scene = st.container()
    grouping, confirmed = decisions(parts, edges, answer, folder, key)
    if not grouping:
        return
    aligned = bool(overlay) and overlay[0] >= checks.SETTINGS["gate"]["outer"]
    combined = combine(parts, grouping, models)
    combined = add_images(combined, root, code, data, groups, view, aligned)
    with scene:
        viewer(data={"parts": combined}, key=key + review.fingerprint(grouping)[:12])
        if overlay:
            with st.expander(f"정면 외곽 겹침 {overlay[0]}%　·　솔리드 간섭 {len(clashes)}건"):
                st.caption(
                    "파랑은 일치, 주황은 도면에만, 청록은 모델에만 있는 영역입니다. "
                    "축척 기준 정면 외곽 비교로 내부 홀이나 제작 방식은 검증되지 않습니다."
                )
                st.image(overlay[1], width="content")
                if metrics:
                    st.caption(
                        "내부선 비교　·　정면 원본의 내부 선 중 3D 투영선과 2픽셀 이내로 겹친 비율입니다. 숨은선도 포함될 수 있습니다."
                    )
                    st.image(metrics["image"], width="stretch")
    downloads(folder, code, key, parts, grouping, combined, confirmed)
