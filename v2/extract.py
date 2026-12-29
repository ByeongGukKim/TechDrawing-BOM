"""Read a vector PDF: line segments, text, views and title block. Coordinates are PDF points (y down).

Nothing here interprets the parts. It only gives each view and each text an ID that the AI can cite
and that the checks can measure against.
"""

import re
from collections import defaultdict
from functools import lru_cache

import cv2
import numpy as np
import pymupdf as fitz

TITLE_WORDS = re.compile(
    r"^(Spec\.?|Q'?TY|Material|Finish|DWG\.?|Approval|Check|Design|Scale|3rd PROJ\.?|1st PROJ\.?|Ver|Date|"
    r"Change Description|PAGE|REV\.?|PJT\.?|No\.?|NAME|KS A\d)$",
    re.IGNORECASE,
)
LABEL = re.compile(r"(DETAIL|SECTION|VIEW|SCALE|단면|세부|배율|상세)", re.IGNORECASE)
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
PT_PER_MM = 72 / 25.4


@lru_cache
def _basis(n):
    t = np.linspace(0, 1, n + 1)[:, None]
    return (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t**2, t**3


def _bezier(items, n=8):
    """Points on every curve item of a path: array [curve, n + 1, 2]."""
    p = np.array([i[1:5] for i in items], float)[:, :, None]
    a, b, c, d = _basis(n)
    return a * p[:, 0] + b * p[:, 1] + c * p[:, 2] + d * p[:, 3]


def _dashed(path):
    return bool(re.search(r"\[\s*[\d.]", str(path.get("dashes") or "")))


def _off_circle(p, tol=0.6, rel=0.03):
    """True when points do not lie on one circle (within max(tol, rel * radius))."""
    if len(p) < 6:
        return False
    a = np.column_stack([2 * p, np.ones(len(p))])
    sol, *_ = np.linalg.lstsq(a, (p ** 2).sum(axis=1), rcond=None)
    r = np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 1e-9))
    err = np.abs(np.hypot(p[:, 0] - sol[0], p[:, 1] - sol[1]) - r)
    return bool(err.max() > max(tol, rel * r))


def segments(drawings):
    """Every stroked piece as (x0, y0, x1, y1, width, dashed, curve, freehand).

    `curve` is the size (pt) of a path made of curves only, such as a circle or one of its arcs, else 0.
    Small circles are tapped or bolt holes that the model leaves out. `freehand` marks curve-only paths
    that are not circular: break lines and the boundaries of detail views, which no part can explain.
    `drawings` is page.get_cdrawings(): plain tuples, much faster than the objects of get_drawings().
    """
    out, count, style = [], [], []
    for d in drawings:
        if d.get("type") == "f" or d.get("width") is None and d.get("type") != "s":
            continue
        items, rect = d["items"], d.get("rect")
        curve, freehand, start = 0.0, 0.0, len(out)
        if all(i[0] == "c" for i in items):
            if rect is not None:
                curve = max(rect[2] - rect[0], rect[3] - rect[1], 0.0)
            if items:
                pts = _bezier(items)
                out.extend(np.concatenate([pts[:, :-1], pts[:, 1:]], axis=2).reshape(-1, 4).tolist())
                if curve > 0 and _off_circle(np.vstack([pts[:, :-1].reshape(-1, 2), pts[-1, -1:]])):
                    freehand = 1.0
        else:
            for item in items:
                kind = item[0]
                if kind == "l":
                    out.append(item[1] + item[2])
                    continue
                if kind == "c":
                    pts = _bezier([item])[0]
                    out.extend(np.hstack([pts[:-1], pts[1:]]).tolist())
                    continue
                if kind == "re":
                    x0, y0, x1, y1 = item[1]
                    x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
                    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                elif kind == "qu":
                    ul, ur, ll, lr = item[1]
                    c = [ul, ur, lr, ll]
                else:
                    continue
                out.extend(c[i] + c[(i + 1) % 4] for i in range(4))
        count.append(len(out) - start)
        style.append((float(d.get("width") or 0), _dashed(d), curve, freehand))
    seg = np.hstack([np.array(out, float).reshape(-1, 4),
                     np.repeat(np.array(style, float).reshape(-1, 4), np.array(count, int), axis=0)])
    _mark_freehand_chains(seg)
    return seg


def circles(drawings):
    """Circles and arcs drawn as curve-only paths: rows (cx, cy, r, width, dashed, sweep°), page pt.

    Exact from the vector data. A hole is a full solid circle; a tapped hole also has a thin, partial
    concentric arc (the thread) a little larger."""
    rows = []
    for d in drawings:
        items = d["items"]
        if d.get("type") == "f" or not items or not all(i[0] == "c" for i in items):
            continue
        pts = _bezier(items, n=4)
        pts = np.vstack([pts[:, :-1].reshape(-1, 2), pts[-1, -1:]])
        a = np.column_stack([2 * pts, np.ones(len(pts))])
        sol, *_ = np.linalg.lstsq(a, (pts ** 2).sum(axis=1), rcond=None)
        r = float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 1e-9)))
        if np.abs(np.hypot(pts[:, 0] - sol[0], pts[:, 1] - sol[1]) - r).max() > max(0.05, 0.03 * r):
            continue
        ends = np.array([i[1] for i in items] + [items[-1][4]], float)
        sweep = abs(np.degrees(np.unwrap(np.arctan2(ends[:, 1] - sol[1], ends[:, 0] - sol[0])))[-1]
                    - np.degrees(np.arctan2(ends[0, 1] - sol[1], ends[0, 0] - sol[0])))
        rows.append((sol[0], sol[1], r, float(d.get("width") or 0), float(_dashed(d)),
                     min(float(sweep), 360.0)))
    return np.array(rows, float).reshape(-1, 6)


def _mark_freehand_chains(seg, short=30.0, long=80.0):
    """Break lines exported as many straight pieces: chains of mostly oblique pieces off any circle.

    Detail boundaries are often drawn with long strokes (up to `long` pt). Such a stroke joins the
    chain only when, at both ends, the strokes of the same weight it meets are oblique or turn from it
    by less than 35 degrees; a slanted CAD edge (a chamfer, a sloped wall) meets an upright or level
    edge at a corner, and a real edge between two bends of a boundary meets them at a sharp turn."""
    if not len(seg):
        return
    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    angle = np.degrees(np.arctan2(np.abs(seg[:, 3] - seg[:, 1]), np.abs(seg[:, 2] - seg[:, 0])))
    oblique = (angle > 0.5) & (angle < 89.5)  # CAD edges are exactly square; a curve's pieces are not
    plain = (seg[:, 5] == 0) & (seg[:, 6] == 0) & (length > 0.05)

    grid = np.rint(seg[:, :4] * 2).astype(int)
    at = list(zip(zip(grid[:, 0].tolist(), grid[:, 1].tolist()), zip(grid[:, 2].tolist(), grid[:, 3].tolist())))
    size, slanted, pen = length.tolist(), oblique.tolist(), seg[:, 4].tolist()  # plain values: quick to index

    stroke = plain & (length >= short) & (length < long)
    near = {k: [] for i in np.flatnonzero(stroke).tolist() for k in at[i]}
    for i in np.flatnonzero(plain & (length < long)).tolist():
        for k in at[i]:
            if k in near:
                near[k].append(i)

    def smooth(i, j):  # the two strokes turn by less than 35 degrees where they meet
        d, e = seg[i, 2:4] - seg[i, 0:2], seg[j, 2:4] - seg[j, 0:2]
        return abs(d @ e) / (length[i] * length[j]) > np.cos(np.radians(35))

    def runs_on(k, i):
        others = [j for j in near[k] if j != i and abs(pen[j] - pen[i]) < 0.01]
        if slanted[i]:
            return bool(others) and all(slanted[j] or smooth(i, j) for j in others)
        return any(slanted[j] for j in others) and all(smooth(i, j) for j in others)

    for i in np.flatnonzero(stroke).tolist():
        stroke[i] = runs_on(at[i][0], i) and runs_on(at[i][1], i)
    cand = np.flatnonzero(plain & ((length < short) | stroke)).tolist()
    if not cand:
        return
    ends = defaultdict(list)
    for i in cand:
        for k in at[i]:
            ends[k].append(i)

    def bent(k, i):  # an oblique piece of the same weight meets this end
        return any(slanted[j] and abs(pen[j] - pen[i]) < 0.01 for j in ends[k] if j != i)

    # The chain is the curve's own pieces: its oblique pieces, and an upright piece only where it sits
    # between two bends (where the curve turns vertical or flat). Straight edges that meet it stay out,
    # so in a small detail the boundary is not lumped together with the part it surrounds.
    member = {i for i in cand if slanted[i] or stroke[i]
              or (size[i] < 4 and (bent(at[i][0], i) or bent(at[i][1], i)))
              or (bent(at[i][0], i) and bent(at[i][1], i))}
    link = {i: i for i in member}

    def root(i):
        while link[i] != i:
            link[i] = link[link[i]]
            i = link[i]
        return i

    for met in ends.values():  # one line weight per chain, so hatching never joins an edge to a break line
        met = [i for i in met if i in member]
        for j in met[1:]:
            same = [k for k in met if abs(pen[k] - pen[j]) < 0.01]
            if same[0] != j:
                link[root(j)] = root(same[0])
    groups = defaultdict(list)
    for i in member:
        groups[root(i)].append(i)
    for members in groups.values():
        m = np.array(members)
        if len(members) < 6:
            if len(members) >= 2 and _short_break(seg, m, length, oblique, ends, smooth):
                seg[m, 7] = 1.0
            continue
        if length[m][oblique[m]].sum() < 0.6 * length[m].sum():
            continue
        # A circle or arc exported as straight pieces has its vertices exactly on the circle; a break
        # line that bows like an arc is drawn by hand and strays from it.
        if _off_circle(np.vstack([seg[m, 0:2], seg[m, 2:4]]), 0.1, 0.002):
            seg[m, 7] = 1.0


def _short_break(seg, m, length, oblique, ends, smooth):
    """A break line of only a few strokes: every stroke oblique, joined end to end with gentle turns
    that bend it (one straight slanted edge split in pieces is not a break line),
    meeting no other oblique stroke, and (with three or more strokes) not on one circle. Its ends may
    stop on the upright or level edges it cuts off."""
    if not oblique[m].all() or length[m].min() < 2:
        return False
    d = seg[m, 2:4] - seg[m, 0:2]
    d = d / length[m][:, None]
    if np.abs(d @ d.T).min() > np.cos(np.radians(5)):  # one straight slanted edge split in pieces
        return False
    inside = set(int(i) for i in m)
    for i in m:
        for x, y in ((seg[i, 0], seg[i, 1]), (seg[i, 2], seg[i, 3])):
            for j in ends[(round(x * 2), round(y * 2))]:
                if j != i and abs(seg[j, 4] - seg[i, 4]) < 0.01 and (oblique[j] if j not in inside else not smooth(i, j)):
                    return False
    pts = np.unique(np.round(np.vstack([seg[m, 0:2], seg[m, 2:4]]), 3), axis=0)
    if len(m) >= 3:
        a = np.column_stack([2 * pts, np.ones(len(pts))])
        sol, *_ = np.linalg.lstsq(a, (pts ** 2).sum(axis=1), rcond=None)
        r = np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 1e-9))
        return bool(np.abs(np.hypot(pts[:, 0] - sol[0], pts[:, 1] - sol[1]) - r).max() > max(0.1, 0.002 * r))
    return True


def texts(page):
    """One entry per text line: text, box and size."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = " ".join(s["text"].strip() for s in spans)
            x0 = min(s["bbox"][0] for s in spans)
            y0 = min(s["bbox"][1] for s in spans)
            x1 = max(s["bbox"][2] for s in spans)
            y1 = max(s["bbox"][3] for s in spans)
            out.append({"text": text, "box": [x0, y0, x1, y1], "size": max(s["size"] for s in spans)})
    return out


def outline_width(seg):
    """The pen used for visible outlines: the widest pen that draws a fair share of all solid lines."""
    solid = seg[seg[:, 5] == 0]
    if not len(solid):
        return 0.0
    length = np.hypot(solid[:, 2] - solid[:, 0], solid[:, 3] - solid[:, 1])
    share = defaultdict(float)
    for w, n in zip(np.round(solid[:, 4], 2), length):
        share[w] += n
    total = sum(share.values()) or 1
    common = [w for w, n in share.items() if n / total >= 0.04]
    return max(common) if common else 0.0


def _frame(seg, w, h):
    """Inner drawing frame from the border lines, else the page with a margin.

    A border line runs along nearly the whole page, close to its edge. A long product can be drawn over
    60 % of the page: taking its edges for the border would drop every view beyond them."""
    x0, y0, x1, y1 = 0.0, 0.0, w, h
    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    vertical = (np.abs(seg[:, 2] - seg[:, 0]) < 1) & (length > 0.8 * h)
    horizontal = (np.abs(seg[:, 3] - seg[:, 1]) < 1) & (length > 0.8 * w)
    xs = seg[vertical, 0]
    ys = seg[horizontal, 1]
    if len(xs):
        left, right = xs[xs < 0.12 * w], xs[xs > 0.88 * w]
        x0 = left.max() if len(left) else x0
        x1 = right.min() if len(right) else x1
    if len(ys):
        top, bottom = ys[ys < 0.12 * h], ys[ys > 0.88 * h]
        y0 = top.max() if len(top) else y0
        y1 = bottom.min() if len(bottom) else y1
    return [x0 + 4, y0 + 4, x1 - 4, y1 - 4]


def _blocked(page_texts):
    """Title block and the tolerance table: boxes around their key words."""
    boxes = []
    title = [t["box"] for t in page_texts if TITLE_WORDS.match(t["text"].strip())]
    if len(title) >= 3:
        a = np.array(title)
        # Keep the cluster in the lower right where most title words sit.
        cx, cy = np.median(a[:, 0]), np.median(a[:, 1])
        near = a[(np.abs(a[:, 0] - cx) < 400) & (np.abs(a[:, 1] - cy) < 200)]
        boxes.append([near[:, 0].min() - 60, near[:, 1].min() - 40, near[:, 2].max() + 200, near[:, 3].max() + 30])
    for t in page_texts:
        if t["text"].lower().startswith("tolerance for unspecified"):
            x0, y0, x1, _ = t["box"]
            boxes.append([x0 - 10, y0 - 5, x1 + 10, y0 + 140])
    return boxes


def _inside(x, y, box):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def parse_title(page_texts):
    """Values written to the right of the title-block captions."""
    keys = {"spec": r"^Spec", "qty": r"^Q'?TY", "material": r"^Material", "finish": r"^Finish",
            "name": r"^DWG\.?\s*NAME|^NAME", "code": r"^DWG\.?\s*No|^No\.$", "scale": r"^Scale"}
    found = {}
    for key, pat in keys.items():
        for t in page_texts:
            if not re.match(pat, t["text"].strip(), re.IGNORECASE):
                continue
            x0, y0, x1, y1 = t["box"]
            cy = (y0 + y1) / 2
            right = [u for u in page_texts if u["box"][0] > x1 - 2 and abs((u["box"][1] + u["box"][3]) / 2 - cy) < 14
                     and u["box"][0] - x1 < 180 and not TITLE_WORDS.match(u["text"].strip())]
            below = [u for u in page_texts if abs(u["box"][0] - x0) < 30 and 0 < u["box"][1] - y1 < 25
                     and not TITLE_WORDS.match(u["text"].strip())]
            pick = sorted(right, key=lambda u: u["box"][0]) or below
            if key == "scale":
                pick = [u for u in below + right if re.fullmatch(r"\d+\s*/\s*\d+", u["text"].strip())]
            if pick:
                found[key] = pick[0]["text"].strip()
                break
    m = re.search(r"BP\d{3}-\d{6}-\d{2}", " ".join(t["text"] for t in page_texts))
    if m:
        found["code"] = m.group(0)
    return found


def views(seg, width, frame, blocked, page_size):
    """Groups of outline strokes standing apart from each other. Box in points."""
    w, h = page_size
    mask = np.zeros((int(h) + 1, int(w) + 1), np.uint8)
    pen = seg[(seg[:, 4] >= 0.75 * width - 1e-6) & (seg[:, 5] == 0)] if width > 0 else seg[seg[:, 5] == 0]
    mx, my = (pen[:, 0] + pen[:, 2]) / 2, (pen[:, 1] + pen[:, 3]) / 2

    def within(b):
        return (b[0] <= mx) & (mx <= b[2]) & (b[1] <= my) & (my <= b[3])

    ok = within(frame)
    for b in blocked:
        ok &= ~within(b)
    keep = pen[ok, :4]
    for x0, y0, x1, y1 in keep.astype(int).tolist():
        cv2.line(mask, (x0, y0), (x1, y1), 255, 1)
    grown = cv2.dilate(mask, np.ones((13, 13), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown)
    drawn = np.bincount(labels[mask > 0], minlength=n)
    found = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw < 25 or bh < 25:
            continue
        if drawn[i] < 40:
            continue
        found.append([float(x + 6), float(y + 6), float(x + bw - 6), float(y + bh - 6)])
    # A group lying inside a bigger one (circles inside a plate) is part of that view.
    found.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    merged = []
    for b in found:
        if any(o[0] - 3 <= b[0] and o[1] - 3 <= b[1] and b[2] <= o[2] + 3 and b[3] <= o[3] + 3 for o in merged):
            continue
        if max(b[2] - b[0], b[3] - b[1]) < 8 * PT_PER_MM:
            continue
        merged.append(b)
    merged.sort(key=lambda b: (round(b[1] / 60), b[0]))
    return merged, keep


def read(pdf_path):
    """All pages of one PDF."""
    pages = []
    with fitz.open(pdf_path) as doc:
        for index, page in enumerate(doc):
            w, h = page.rect.width, page.rect.height
            drawings = page.get_cdrawings()
            seg = segments(drawings)
            tx = texts(page)
            width = outline_width(seg)
            frame = _frame(seg, w, h) if len(seg) else [0, 0, w, h]
            blocked = _blocked(tx)
            boxes, outline = views(seg, width, frame, blocked, (w, h))
            title = parse_title(tx)
            pages.append({"index": index, "size": [w, h], "rotation": page.rotation, "segments": seg,
                          "circles": circles(drawings),
                          "outline": outline, "pen": width, "texts": tx, "frame": frame,
                          "blocked": blocked, "view_boxes": boxes, "title": title})
    return pages


def group_by_drawing(pages):
    """Pages that share a drawing number belong to one drawing."""
    groups, order = {}, []
    last = None
    for p in pages:
        code = p["title"].get("code") or last or f"PAGE{p['index'] + 1}"
        if code not in groups:
            groups[code] = []
            order.append(code)
        groups[code].append(p)
        last = code
    return [(code, groups[code]) for code in order]


def _box_distance(cx, cy, box):
    """Distance from a point to a view: outside, to the box; inside, to the nearest edge (labels sit at edges)."""
    x0, y0, x1, y1 = box
    dx, dy = max(x0 - cx, 0, cx - x1), max(y0 - cy, 0, cy - y1)
    if dx == 0 and dy == 0:
        return min(cx - x0, x1 - cx, cy - y0, y1 - cy)
    return float(np.hypot(dx, dy))


def describe(code, pages):
    """IDs for views and texts of one drawing. Text near a view is attached to it."""
    views_out, texts_out = [], []
    for k, p in enumerate(pages, 1):
        tag = f"P{k}" if len(pages) > 1 else ""
        page_views = []
        labels = defaultdict(list)
        for t in p["texts"]:
            if not LABEL.search(t["text"]) or not p["view_boxes"]:
                continue
            cx, cy = (t["box"][0] + t["box"][2]) / 2, (t["box"][1] + t["box"][3]) / 2
            d = [_box_distance(cx, cy, b) for b in p["view_boxes"]]
            if min(d) < 60:
                labels[int(np.argmin(d))].append(t["text"])
        for j, box in enumerate(p["view_boxes"], 1):
            vid = f"{tag}V{j}" if tag else f"V{j}"
            x0, y0, x1, y1 = box
            page_views.append({"id": vid, "page": k, "box": [round(v, 1) for v in box],
                               "size_mm_on_paper": [round((x1 - x0) / PT_PER_MM, 1), round((y1 - y0) / PT_PER_MM, 1)],
                               "label": " / ".join(labels[j - 1])[:160]})
        views_out.extend(page_views)
        for i, t in enumerate(p["texts"], 1):
            cx, cy = (t["box"][0] + t["box"][2]) / 2, (t["box"][1] + t["box"][3]) / 2
            if any(_inside(cx, cy, b) for b in p["blocked"]) or not _inside(cx, cy, p["frame"]):
                continue
            # A detail drawn inside another view's box: text close to the small view belongs to it.
            near, best = None, 1e9
            close = []
            for v in page_views:
                bx0, by0, bx1, by1 = v["box"]
                d = float(np.hypot(max(bx0 - cx, 0, cx - bx1), max(by0 - cy, 0, cy - by1)))
                if d < 30:
                    close.append(((bx1 - bx0) * (by1 - by0), v["id"]))
                if d < best:
                    best, near = d, v["id"]
            if close:
                best, near = 0.0, min(close)[1]
            texts_out.append({"id": f"{tag}T{i}", "page": k, "text": t["text"],
                              "at": [round(cx, 1), round(cy, 1)], "view": near if best < 90 else None,
                              "numbers": [float(x) for x in NUMBER.findall(t["text"])][:6]})
    title = {}
    for p in pages:
        for key, value in p["title"].items():
            title.setdefault(key, value)
    return {"code": code, "title": title, "views": views_out, "texts": texts_out,
            "pages": [{"page": k, "size": p["size"], "pen": p["pen"]} for k, p in enumerate(pages, 1)]}


def render(page_index, pdf_path, long_side, boxes=None, labels=None):
    """PNG of one page; view boxes drawn in with their IDs when given."""
    with fitz.open(pdf_path) as doc:
        page = doc[page_index]
        zoom = long_side / max(page.rect.width, page.rect.height)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    for box, label in zip(boxes or [], labels or []):
        x0, y0, x1, y1 = (int(v * zoom) for v in box)
        cv2.rectangle(img, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), (0, 140, 255), 3)
        size = max(1.0, long_side / 2200)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, 3)
        cv2.rectangle(img, (x0 - 4, y0 - 12 - th), (x0 + tw + 6, y0 - 4), (0, 140, 255), -1)
        cv2.putText(img, label, (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 3)
    return img, zoom
