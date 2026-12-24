"""Keep review BOM and derived drawings separate from the original 2D reports."""

import json
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import pymupdf as fitz
from openpyxl import Workbook

from . import families

COLORS = [
    "5189da",
    "4ba699",
    "f09a55",
    "8d7ccc",
    "d96e73",
    "3294b5",
    "789d52",
    "bc80bf",
    "d8a936",
    "6595a2",
    "7e87bd",
    "ca6860",
]


def separate_in_view(parts, span):
    """Place the largest pieces first. Resolve projected overlaps in the default isometric view."""
    if len(parts) < 2:
        return
    theta, phi = -0.57, 0.38
    ca, sa, cb, sb = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
    axes = np.array([[ca, 0, -sa], [sa * sb, -cb, ca * sb]])
    outlines = []
    for p in parts:
        screen = (np.reshape(p["verts"], (-1, 3)) + p["move"]) @ axes.T
        outlines.append((screen.min(axis=0), screen.max(axis=0)))
    placed = []
    gap = span * 0.035
    for i in sorted(range(len(parts)), key=lambda k: -np.prod(outlines[k][1] - outlines[k][0])):
        lo, hi = outlines[i]
        shifts = [np.zeros(2)]
        for low, high in placed:
            shifts.extend(
                (
                    [low[0] - hi[0] - gap, 0],
                    [high[0] - lo[0] + gap, 0],
                    [0, low[1] - hi[1] - gap],
                    [0, high[1] - lo[1] + gap],
                )
            )
        for shift in sorted(shifts, key=lambda v: v[0] ** 2 + v[1] ** 2 * 1.45):
            if all(
                np.any(hi + shift + gap * 0.99 <= low) or np.any(lo + shift >= high + gap * 0.99)
                for low, high in placed
            ):
                parts[i]["move"] = (parts[i]["move"] + np.asarray(shift) @ axes).tolist()
                placed.append((lo + shift, hi + shift))
                break


def combine(models, groups, parts=()):
    source = {m["id"]: m for m in models}
    details = {p["id"]: p for p in parts}
    out = []
    for ids in groups:
        members = [source[k] for k in ids]
        verts, tris = [], []
        for m in members:
            offset = len(verts) // 3
            verts.extend(m["verts"])
            tris.extend(v + offset for v in m["tri"])
        xyz = np.reshape(verts, (-1, 3))
        out.append(
            {
                "id": "+".join(ids),
                "name": " + ".join(m["name"] for m in members),
                "note": " · ".join(m["note"] for m in members),
                "verts": verts,
                "tri": tris,
                "label": details.get(ids[0], {}).get("group", ""),
                "ref": details.get(ids[0], {}).get("ref") if len(ids) == 1 else None,
                "marks": [v for k in ids for v in details.get(k, {}).get("marks", [])],
                "bounds": [xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()],
            }
        )
    bounds = np.array([m["bounds"] for m in out])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    span = hi - lo
    center = (lo + hi) / 2
    for i, m in enumerate(out):
        size = bounds[i, 1] - bounds[i, 0]
        delta = (bounds[i].mean(axis=0) - center) / np.maximum(span, 1)
        shortest = size.argmin()
        delta[shortest] += 0.64 if delta[shortest] >= 0 else -0.64
        m["move"] = (delta * span.max() * 0.48).tolist()
        m["size"] = " × ".join(f"{v:.2f}".rstrip("0").rstrip(".") for v in size)
        m["note"] = f"외곽 X × Y × Z　{m['size']} mm　·　" + m["note"]
    separate_in_view(out, span.max())
    kinds = families.classify(out)
    for i, (code, members) in enumerate(zip(families.codes(out, kinds), kinds)):
        for k in members:
            out[k].update(kind=i, code=code, color=COLORS[i % len(COLORS)])
    return out


def by_kind(models):
    """One representative, the quantity and the member IDs of each identical part."""
    kinds = {}
    for m in models:
        kinds.setdefault(m["kind"], []).append(m)
    return [
        (rows[0], len(rows), families.ranges(m["id"] for m in rows))
        for _, rows in sorted(kinds.items())
    ]


def viewer_assets():
    folder = Path(__file__).parent
    return {ext: (folder / f"viewer.{ext}").read_text("utf8") for ext in ("html", "css", "js")}


def standalone(models, code, status):
    assets = viewer_assets()
    script = assets["js"].removeprefix("export default ")
    payload = json.dumps({"parts": models}, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{escape(code)} · 용접 전 구성</title><style>
    body{{margin:24px auto;padding:0 18px;background:#f1f5fb;max-width:1320px;color:#132949;font:14px 'Malgun Gothic',sans-serif}}
    {assets["css"]}
    .stage{{height:clamp(380px,65vh,800px)}} #list{{max-height:65vh}}
    </style><h2>{escape(code)} · 용접 전 구성</h2>
    <p>{escape(status)} · 완성품 1개 기준 · 형상과 이음부는 추정값입니다. 제작 전 원본을 확인하세요.</p>
    {assets["html"]}<script>({script})({{parentElement:document,data:{payload}}})</script></html>""".encode()


def workbook(models, status):
    book = Workbook()
    sheet = book.active
    sheet.title = "용접 전 부품"
    sheet.append(["품번", "부품명", "수량", "외곽 X × Y × Z (mm)", "구성 번호", "검토 상태", "근거"])
    for m, quantity, members in by_kind(models):
        sheet.append([m["code"], m["name"], quantity, m["size"], members, status, m["note"]])
        for cell in sheet[sheet.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"
    buf = BytesIO()
    book.save(buf)
    return buf.getvalue()


def projections(models):
    """Vector views for review only. One page per kind of part, independently fitted."""
    with fitz.open() as pdf:
        for i, (m, quantity, _) in enumerate(by_kind(models), 1):
            page = pdf.new_page(width=842, height=595)
            page.insert_text(
                (25, 35),
                f"PRE-WELD / {i:02d}   {m['code'].replace('·', '/')}   x {quantity}    |    CONCEPT ONLY  /  NOT TO SCALE",
                fontsize=12,
            )
            xyz = np.reshape(m["verts"], (-1, 3))
            edges = list(families.feature_edges(xyz, m["tri"]))
            scale = 240 / max(float(np.ptp(xyz, axis=0).max()), 0.001)
            for n, (label, axis) in enumerate([("FRONT", [0, 1]), ("SIDE", [2, 1]), ("TOP", [0, 2])]):
                uv = xyz[:, axis] * [1, -1]
                uv -= uv.min(axis=0)
                uv = uv * scale + [145 + 274 * n, 285] - uv.max(axis=0) * scale / 2
                page.insert_text((110 + n * 274, 500), label, fontsize=10)
                pen = page.new_shape()
                lines = {tuple(sorted((tuple(uv[j]), tuple(uv[k])))) for j, k in edges}
                for edge in lines:
                    if edge[0] != edge[1]:
                        pen.draw_line(*edge)
                pen.finish(width=0.65, color=(0.1, 0.2, 0.35))
                pen.commit()
            page.insert_text(
                (25, 560), "XYZ BOUNDS (mm)    " + m["size"].replace("×", "x"), fontsize=11
            )
        return pdf.tobytes(deflate=True)
