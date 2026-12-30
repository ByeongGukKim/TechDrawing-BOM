"""3D viewer page, BOM rows and workbook, and small pictures of parts."""

import json
from html import escape
from io import BytesIO
from pathlib import Path

import cv2
import model3d
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

COLORS = ["2f6fde", "e0703a", "2a9d6f", "c94f7c", "7a5cd1", "c9a227", "3aa6c9", "8a8f3a", "d1495b", "5c7a99"]
KIND_KO = {"plate": "판재", "block": "블록", "pipe": "파이프", "bar": "환봉/각재", "purchased": "구매품", "other": "기타"}
ROOT = Path(__file__).parent
CHECK = "확인 필요"  # column: why a person should look at the holes of a part


def spec(part):
    """A readable size: plate t×W×L, pipe OD/ID × L, block W×D×H."""
    s = sorted(abs(v) for v in part["size"])
    fmt = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")
    if part["shape"] == "cylinder":
        k = model3d.AXES[part["axis"]]
        length = part["size"][k]
        od = max(part["size"][i] for i in range(3) if i != k)
        inner = f"/Ø{fmt(part['inner_diameter'])}" if part["inner_diameter"] > 0 else ""
        return f"Ø{fmt(od)}{inner} × {fmt(length)}"
    if part["shape"] == "prism":
        length = abs(part["size"][model3d.AXES[part["axis"]]])
        sides = _sides(part["profile"])
        if len(sides) == 4:  # a sloped plate: short sides are its thickness, unless the extrusion is thinner
            dims = sorted([min(sides), max(sides), length])
            return f"{fmt(dims[0])}T × {fmt(dims[1])} × {fmt(dims[2])}"
        a, b = sorted(np.ptp(np.asarray(part["profile"], float), axis=0))
        return f"{fmt(length)}T × {fmt(a)} × {fmt(b)} ({len(sides)}각형)"
    if part["kind"] == "plate":
        return f"{fmt(s[0])}T × {fmt(s[1])} × {fmt(s[2])}"
    return " × ".join(fmt(v) for v in part["size"])


def _sides(profile):
    p = np.asarray(profile, float)
    return [float(v) for v in np.round(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1), 1)]


def machining(part):
    """Holes of a part in short: 'M8 탭 ×16, Ø11 깊이 6.5 ×16, Ø30 관통 ×1'."""
    lo, hi = model3d.box_of(part)
    counts = {}
    for h in part.get("holes", []):
        k = model3d.AXES[h["axis"]]
        through = not h.get("depth") or h["depth"] >= (hi[k] - lo[k]) - 0.05
        name = (h.get("tap") and f"{h['tap']} 탭") or f"Ø{h['diameter']:g}"
        name += "" if through else f" 깊이 {h['depth']:g}"
        counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"{n} ×{c}" for n, c in sorted(counts.items()))


def checks(parts, known=()):
    """Why the holes of these parts need a person's look: every reason once, after those already `known`."""
    return list(dict.fromkeys([*known, *(r for p in parts for r in p.get("checks") or [])]))


def item_code(i):
    return chr(ord("A") + i) if i < 26 else f"Z{i - 25}"


def models(parts, shapes, items):
    """Viewer records; `items` = identity.group(parts). Viewer axes: x = X, y = Z (up), z = -Y (front toward the viewer)."""
    out = []
    kind_of = {p["id"]: (i, item_code(i)) for i, (members, *_) in enumerate(items) for p in members}
    for p, shape in zip(parts, shapes):
        if shape is None:
            continue
        verts, tri = model3d.mesh(shape)
        v = np.asarray(verts, float).reshape(-1, 3)
        v = np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
        i, code = kind_of[p["id"]]
        out.append({
            "id": p["id"], "name": p["name"], "kind": i, "code": code, "color": COLORS[i % len(COLORS)],
            "verts": np.round(v, 3).ravel().tolist(), "tri": [int(t) for t in tri],
            "note": f"{spec(p)} · {KIND_KO.get(p['kind'], p['kind'])} · {p['material']} · 확신 {p['confidence']}"
                    + (f" · 가공 {machining(p)}" if p.get("holes") else "")
                    + (f" · {CHECK}: {' / '.join(checks([p]))}" if p.get("checks") else "")
                    + (f" · {p['note']}" if p["note"] else ""),
            "label": "", "ref": None, "marks": [],
            "bounds": [v.min(axis=0).tolist(), v.max(axis=0).tolist()],
        })
    if not out:
        return out
    b = np.array([m["bounds"] for m in out])
    lo, hi = b[:, 0].min(axis=0), b[:, 1].max(axis=0)
    span, center = hi - lo, (lo + hi) / 2
    for m in out:
        mid = np.mean(m["bounds"], axis=0)
        m["move"] = ((mid - center) / np.maximum(span, 1) * span.max() * 0.6).tolist()
        size = np.subtract(m["bounds"][1], m["bounds"][0])
        m["size"] = " × ".join(f"{x:.1f}".rstrip("0").rstrip(".") for x in size)
    return out


def viewer(records, title, status):
    """The 3D page of one drawing or part: one file that also works when saved and opened by itself."""
    assets = {e: (ROOT / "viewer" / f"viewer.{e}").read_text("utf8") for e in ("html", "css", "js")}
    theme = (ROOT / "viewer" / "theme.css").read_text("utf8")
    script = assets["js"].removeprefix("export default ")
    payload = json.dumps({"parts": records}, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    one = len(records) < 2  # nothing to list, take apart or look inside of
    scene = assets["html"].replace('class="scene"', 'class="scene one"') if one else assets["html"]
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>
{theme}{assets["css"]}
body{{display:flex;flex-direction:column;height:100vh;min-height:420px;padding:8px}}header{{padding:0 2px 6px}}h1{{font-size:18px;margin:0;display:inline}}
.scene{{flex:1;min-height:0}}
</style><header><h1>{escape(title)}</h1> <span class="soft">{escape(status)}{"" if one else " · 용접 전 부품, 완성품 1개 기준"}</span></header>
{scene}<script>({script})({{parentElement:document,data:{payload}}})</script></html>""".encode()


def bom_rows(items, quantity):
    """One row per item of identity.group(parts)."""
    rows = []
    for i, (members, material, _) in enumerate(items):
        p = members[0]
        rows.append({
            "품번": item_code(i), "부품명": p["name"], "종류": KIND_KO.get(p["kind"], p["kind"]), "재질": material,
            "규격": spec(p), "가공": machining(p), CHECK: " / ".join(checks(members)),
            "수량(1개당)": len(members), "총수량": len(members) * max(quantity, 1),
            "확신": min((m["confidence"] for m in members), key=["low", "medium", "high"].index),
            "구성 id": ", ".join(m["id"] for m in members), "근거": ", ".join(p["evidence"]), "비고": p["note"],
            "재질 표기": p["material"],
        })
    return rows


def workbook(sheets):
    """`sheets` = [(name, rows, verdict, notes)]."""
    book = Workbook()
    book.remove(book.active)
    head = PatternFill("solid", fgColor="DCE6F5")
    for name, rows, verdict, notes in sheets:
        ws = book.create_sheet(name[:31])
        ws.append([f"{name} · {verdict}"])
        ws["A1"].font = Font(bold=True, size=12)
        columns = list(rows[0]) if rows else ["품번"]
        ws.append(columns)
        for cell in ws[2]:
            cell.font, cell.fill = Font(bold=True), head
        for r in rows:
            ws.append([r[c] for c in columns])
            for cell in ws[ws.max_row]:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
        ws.append([])
        for n in notes:
            ws.append([n])
        for col, width in zip("ABCDEFGHIJKLMN", (6, 22, 10, 18, 22, 30, 30, 10, 8, 8, 24, 20, 40, 18)):
            ws.column_dimensions[col].width = width
        for row in ws.iter_rows(min_row=3):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
    buf = BytesIO()
    book.save(buf)
    return buf.getvalue()


def picture(shape, size=160):
    """PNG line drawing of one part, seen from the front, right and above."""
    lines = [np.array(line) for line, visible in model3d.projected([shape], "iso")[0] if visible]
    img = np.full((size * 2, size * 2, 3), 255, np.uint8)
    if lines:
        p = np.vstack(lines)
        lo, hi = p.min(axis=0), p.max(axis=0)
        k = (size * 2 - 24) / max((hi - lo).max(), 1e-6)
        for line in lines:
            q = (line - (lo + hi) / 2) * k * [1, -1] + size
            cv2.polylines(img, [np.round(q * 16).astype(np.int32)], False, (110, 60, 20), 2, cv2.LINE_AA, 4)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".png", img)[1].tobytes()
