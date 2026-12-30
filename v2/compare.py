"""One analysed drawing in one frame: its 3D beside the drawing sheet, what to look at, and the BOM.

Everything the page needs is inside its text, so picking a part, a page or a view never goes back to Python.
"""

import base64
import json
import re
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from html import escape
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import cv2
import fitz
import numpy as np
from PIL import Image

import extract
import model3d
import outputs

ROOT = Path(__file__).parent
LONG_SIDE = 4000  # px of the sheet picture: small dimensions stay readable when zoomed in
CROP = 40  # pt around a view box in the saved check pictures (verify.overlay)
FACE = {"front": "정면", "back": "배면", "left": "좌측면", "right": "우측면", "top": "평면", "bottom": "저면"}
VIEW = re.compile(r"^((?:P\d+)?V\d+)\((\w+)( 단면)?\): (.*)$")


def page(folder, code, ids=None, pick=""):
    """The comparison screen as one HTML text.

    `folder` = <run>\\<drawing number>; `ids` = member id -> part ID of the library (may be empty);
    `pick` = a part ID or member id to light at the start.
    """
    folder, ids = Path(folder), ids or {}
    result, description, answer, report = _saved(folder)
    parts = records(folder, answer, description)
    look = {p["id"]: p for p in parts}
    rows = []
    for i, r in enumerate(result.get("bom") or []):
        members = _members(r)
        rows.append({"id": next((ids[m] for m in members if m in ids), ""), "name": r.get("부품명", ""), "spec": r.get("규격", ""),
                     "mach": r.get("가공", ""), "mat": r.get("재질", ""), "n": r.get("수량(1개당)", ""), "total": r.get("총수량", ""),
                     "check": r.get(outputs.CHECK, ""), "members": members,
                     "color": next((look[m]["color"] for m in members if m in look), outputs.COLORS[i % len(outputs.COLORS)])})
    for p in parts:
        p["code"] = ids.get(p["id"], "")
    at = next(([i, pick if pick in r["members"] else ""] for i, r in enumerate(rows)
               if pick and (pick in r["members"] or pick == r["id"])), None)
    drawn = sheets(folder, description)
    data = {"parts": parts, "rows": rows, "issues": issues(result, ids, description, drawn), "pick": at,
            "failed": result.get("verdict") == "실패", **_sheet_data(folder, description, answer, report, drawn)}
    return _html(code, data)


def sheet(folder, members, title=""):
    """Only the drawing sheet, zoomed to where these member ids are drawn, as one HTML text."""
    folder, members = Path(folder), list(members)
    _, description, answer, report = _saved(folder)
    parts = [p for p in records(folder, answer, description) if p["id"] in members]
    data = _sheet_data(folder, description, answer, report, [], members)
    # Only the pages that show the part, so the panel opens fast.
    shown = {v["page"] for v in data["views"] if v["parts"] or v["id"] in data["best"].values()}
    shown |= {b[0] for m in members for b in data["marks"].get(m, [])}
    drawn = sheets(folder, description, shown)
    data = _sheet_data(folder, description, answer, report, drawn, members)
    return _html(title, {"parts": parts, "rows": None, "members": members, "title": title, **data}, "alone")


# ---------------------------------------------------------------- reading a saved analysis
def _json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf8"))
    except (OSError, ValueError):
        return default


def _saved(folder):
    """result, drawing, AI answer and check report of the chosen round; empty where a file is missing."""
    result = _json(folder / "result.json", {})
    best = result.get("best_round")
    return (result, _json(folder / "drawing.json", {}), _json(folder / f"model_round{best}.json", {}),
            _json(folder / f"verify_round{best}.json", {}))


def _members(row):
    return [m for m in str(row.get("구성 id") or "").split(", ") if m]


def records(folder, answer=None, description=None):
    """The 3D of a drawing as outputs.models() made it: read back from its viewer.html, else built again."""
    try:
        text = (Path(folder) / "viewer.html").read_text(encoding="utf8")
        found = re.search(r'data:(?=\{"parts": ?\[)', text)
        if found:
            return json.JSONDecoder().raw_decode(text, found.end())[0]["parts"]
    except (OSError, ValueError):
        pass
    built = []
    for p in (answer or {}).get("parts", []):
        try:
            p = model3d.normalize(p)
            built.append((p, model3d.solid(p)))
        except Exception:  # noqa: BLE001 - a part that cannot be built is left out, as in the analysis
            continue
    if not built:
        return []
    import identity
    parts = [p for p, _ in built]
    return outputs.models(parts, [s for _, s in built], identity.group(parts, ((description or {}).get("title") or {}).get("material", "")))


# ---------------------------------------------------------------- the drawing sheet
_PAGES, _LOCK = {}, threading.Lock()
_STEP = np.round(np.arange(256) / 51).astype(np.uint8)
_INDEX = np.dstack([_STEP * 36, _STEP * 6, _STEP])
_PALETTE = [c * 51 for i in range(216) for c in (i // 36, i // 6 % 6, i % 6)]


def _png(samples, width, height):
    """Line art in 216 colours: a quarter of the size of a full colour PNG, and as sharp."""
    rgb = np.frombuffer(samples, np.uint8).reshape(height, width, 3)
    index = cv2.transform(cv2.LUT(rgb, _INDEX), np.ones((1, 3), np.float32)).astype(np.uint8).reshape(height, width)
    img, out = Image.fromarray(index), BytesIO()
    img.putpalette(_PALETTE)
    img.save(out, "PNG", compress_level=3)
    return out.getvalue()


def _render(pdf, indexes):
    """{page index: picture, size in pt and text boxes}. Kept, as the same drawing is opened again and again."""
    stamp = (str(pdf), pdf.stat().st_mtime_ns)
    with _LOCK:  # MuPDF works in one thread only
        missing = [i for i in indexes if (*stamp, i) not in _PAGES]
        if missing:
            fitz.TOOLS.set_aa_level(4)  # half the time of 8, no visible difference at this size
            try:
                with fitz.open(pdf) as doc, ThreadPoolExecutor(3) as pool:
                    for i in missing:
                        rect, drawn = doc[i].rect, doc[i].get_displaylist()
                        zoom = LONG_SIDE / max(rect.width, rect.height)
                        pix = drawn.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                        words = fitz.TextPage(drawn.get_textpage(0))
                        lines = extract.texts(SimpleNamespace(get_text=lambda kind, words=words: words.extractDICT()))
                        _PAGES[(*stamp, i)] = {"png": pool.submit(_png, pix.samples, pix.width, pix.height),
                                               "size": [rect.width, rect.height], "texts": [t["box"] for t in lines]}
            finally:
                fitz.TOOLS.set_aa_level(8)
        out = {i: _PAGES[(*stamp, i)] for i in indexes}
        while len(_PAGES) > 40:
            _PAGES.pop(next(iter(_PAGES)))
    return {i: dict(p, png=p["png"].result()) for i, p in out.items()}


def sheets(folder, description, only=None):
    """Pages of the drawing: number, picture, size in pt and text boxes. Clean from the PDF when its pages are
    those of the drawing, else the saved pictures with the view boxes on them."""
    pages, pdf = description.get("pages") or [], Path(folder).parent / "source.pdf"
    try:
        with fitz.open(pdf) as doc:
            count = doc.page_count
        if not pages or count == len(pages):
            wanted = [k for k in range(1, count + 1) if not only or k in only]
            drawn = _render(pdf, [k - 1 for k in wanted])
            return [{"n": k, **drawn[k - 1]} for k in wanted]
    except (OSError, RuntimeError, ValueError):  # MuPDF errors are RuntimeErrors
        pass
    out = []
    for p in pages:
        file = Path(folder) / f"page{p['page']}.png"
        if file.is_file() and (not only or p["page"] in only):
            out.append({"n": p["page"], "png": file.read_bytes(), "size": p["size"], "texts": []})
    return out


def _png_size(file):
    """Width and height from the head of a PNG file, or None."""
    try:
        with open(file, "rb") as f:
            head = f.read(24)
        return struct.unpack(">II", head[16:24]) if head[:4] == b"\x89PNG" and len(head) == 24 else None
    except OSError:
        return None


def crops(folder, description):
    """Where each saved check picture lies on its page: view id -> [x, y, width, height] in pt."""
    out = {}
    for p in description.get("pages") or []:
        full = _png_size(Path(folder) / f"page{p['page']}.png")
        zoom = max(full or (3000,)) / max(p["size"])  # the check pictures are cut from a page of this size
        for v in description.get("views") or []:
            size = v["page"] == p["page"] and _png_size(Path(folder) / "check" / f"{v['id']}.png")
            if size:
                x, y = (max(0, int((c - CROP) * zoom)) / zoom for c in v["box"][:2])
                out[v["id"]] = [round(x, 3), round(y, 3), round(size[0] / zoom, 3), round(size[1] / zoom, 3)]
    return out


def _uri(data):
    return "data:image/png;base64," + base64.b64encode(data).decode()


def _sheet_data(folder, description, answer, report, drawn, members=None):
    """What the sheet pane needs: pages, views with the place of the 3D in them, and the marks of the parts."""
    numbers, places = {p["n"] for p in drawn}, crops(folder, description)
    checked = {r["id"]: r for r in report.get("views") or []}
    views = []
    for v in description.get("views") or []:
        r = checked.get(v["id"], {})
        shown = {m: s for m, s in (r.get("parts") or {}).items() if s[0] >= 8 and s[1] >= 0.5 and (members is None or m in members)}
        views.append({"id": v["id"], "page": v["page"], "box": v["box"], "place": r.get("placement"), "turn": r.get("turn", 0),
                      "axes": model3d.VIEWS.get(r.get("direction")), "detail": r.get("role") == "detail", "parts": shown,
                      "crop": places.get(v["id"]) if v["page"] in numbers else None,
                      "img": _uri((folder / "check" / f"{v['id']}.png").read_bytes())
                      if v["id"] in places and v["page"] in numbers else None})
    boxes = _text_boxes(description, drawn)
    marks = {}
    for p in answer.get("parts") or []:
        if members is None or p["id"] in members:
            cited = dict.fromkeys(t for e in p.get("evidence") or [] for t in re.findall(r"[A-Za-z0-9]+", str(e)))
            marks[p["id"]] = [boxes[t] for t in cited if t in boxes]
    best = {m: c["view"] for m, c in (report.get("parts") or {}).items() if c.get("view") and (members is None or m in members)}
    return {"pages": [{"n": p["n"], "size": p["size"], "img": _uri(p["png"])} for p in drawn], "views": views, "marks": marks, "best": best}


def _text_boxes(description, drawn):
    """Text id -> [page, x0, y0, x1, y1]. drawing.json keeps only the middle of a text; its box is found by that."""
    exact = {(p["n"], round((b[0] + b[2]) / 2, 1), round((b[1] + b[3]) / 2, 1)): b for p in drawn for b in p["texts"]}
    out = {}
    for t in description.get("texts") or []:
        x, y = t["at"]
        w = min(4 + 2.2 * len(t["text"]), 60)
        box = exact.get((t["page"], x, y)) or [x - w, y - 5, x + w, y + 5]
        out[t["id"]] = [t["page"], *(round(c, 1) for c in box)]
    return out


# ---------------------------------------------------------------- what to look at
def issues(result, ids=None, description=None, drawn=()):
    """Everything a person should look at, once each: a short text, and the parts, view or drawing texts it is about."""
    ids, bom = ids or {}, result.get("bom") or []
    name = {m: r.get("부품명", "") for r in bom for m in _members(r)}
    boxes = _text_boxes(description, drawn) if description else {}
    out, threads = [], set()

    def add(text, label="", members=(), view="", full="", texts=()):
        if not any((label, text) == (o["label"], o["text"]) for o in out):
            out.append({"text": text, "label": label, "members": list(members), "view": view, "full": full or text, "at": list(texts)})

    def about(m):
        return ids.get(m, "") or m

    checks = []
    for r in bom:
        members, reasons = _members(r), r.get(outputs.CHECK) or ""
        if reasons:
            threads |= set(re.findall(r"도면의 (\S+) 탭", reasons))
            checks.append((f"{r.get('부품명', '')}: {reasons}", about(members[0]) if members else "", members))
    said = list(result.get("reasons") or []) + [f"형상 겹침 {a} ↔ {b} ({v} mm³)" for a, b, v in result.get("clashes") or []]
    for text in dict.fromkeys(said):
        if m := VIEW.match(text):
            add(f"{FACE.get(m[2], m[2])}{'(단면)' if m[3] else ''}: {_view_text(m[4])}", m[1], view=m[1], full=text)
        elif m := re.match(r"^부품 (\S+): (.*)$", text):
            seen = re.search(r"뷰 (\w+)에서도", text)
            add(f"{name.get(m[1], '')}: {m[2]}".lstrip(": "), about(m[1]), [m[1]], seen[1] if seen else "", text)
        elif m := re.match(r"^근거로 쓰이지 않은 상세도: (.*)$", text):
            for v in m[1].split(", "):
                add("상세도에 맞는 부품이 3D에 없을 수 있음 (어느 부품의 근거로도 쓰이지 않음)", v, view=v)
        elif m := re.match(r"^형상 겹침 (\S+) ↔ (\S+) (.*)$", text):
            add(f"{name.get(m[1], m[1])}와(과) {name.get(m[2], m[2])}이(가) 겹침 {m[3]}", about(m[1]), [m[1], m[2]], full=text)
        elif m := re.match(r"^떨어져 있는 부품: (.*)$", text):
            for group in m[1].split(", "):
                members = group.split("+")
                add(f"다른 부품과 떨어져 있음: {', '.join(name.get(p) or p for p in members)}", about(members[0]), members)
        else:
            m = re.match(r"^(\S+) ", text)
            add(text, about(m[1]) if m and m[1] in name else "", [m[1]] if m and m[1] in name else ())
    for text, label, members in checks:
        add(text, label, members)
    for text in dict.fromkeys(result.get("warnings") or []):
        thread = re.search(r"도면(?:에|의) (\S+) (?:나사|탭)", text)
        if thread and "나사 표기가 있으나" in text and thread[1] in threads:
            continue  # said already at the part that should have it
        m = re.match(r"^(\S+) 근거에", text)
        if spots := re.search(r"\(후보: (.*?)( 등)?\)$", text):  # the parts by the IDs the table shows
            names = dict.fromkeys(about(p) for p in spots[1].split(", "))
            text = f"{text[:spots.start()]}(후보: {', '.join(names)}{spots[2] or ''})"
        found = _noting(thread[1], description, boxes) if thread and description else []
        add(text, about(m[1]) if m else "", [m[1]] if m else (), texts=found)
    return sorted(out, key=lambda o: not o["members"])  # parts first: they decide what the BOM says


def _view_text(numbers):
    """'도면선 설명 95%, 모델선 일치 97%, 한 곳 불일치 98 mm' in words a person needs."""
    gap, spots = re.search(r"한 곳 불일치 (\S+) mm", numbers), re.search(r"작은 형상 (\d+)곳", numbers)
    said = ([f"도면과 3D가 서로 다른 선 {gap[1]} mm"] if gap else []) + ([f"3D에 없는 작은 형상 {spots[1]}곳"] if spots else [])
    return ", ".join(said) or f"도면과 3D가 덜 맞음 ({numbers})"


def _noting(thread, description, boxes):
    """Boxes of the drawing texts that name this thread."""
    want = re.compile(rf"(?<![A-Z0-9]){re.escape(thread)}(?![\d/])")
    return [boxes[t["id"]] for t in description.get("texts") or [] if want.search(re.sub(r"[\s\"”]", "", t["text"].upper()))]


# ---------------------------------------------------------------- the page itself
def _html(title, data, kind=""):
    """viewer/compare.html with the shared look, both scripts and the data in it."""
    read = lambda name: (ROOT / "viewer" / name).read_text(encoding="utf8")
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    fill = {"TITLE": escape(title), "KIND": kind, "CSS": read("theme.css") + read("viewer.css") + read("compare.css"),
            "SCENE": read("viewer.html"), "VIEWER": read("viewer.js").removeprefix("export default "),
            "SCRIPT": read("compare.js"), "DATA": text}
    return re.sub(r"@([A-Z]+)@", lambda m: fill[m[1]], read("compare.html"))
