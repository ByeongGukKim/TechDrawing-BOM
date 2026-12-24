"""Prepare PDFs whose converter dropped all line widths and saved text as strokes.

The original content stays untouched. Recognised outlines are drawn over it with a real
width and readable text is added invisibly, so that every later step can work as usual."""

import re
from collections import Counter, defaultdict
from fnmatch import fnmatch

import numpy as np
import pymupdf as fitz
from shapely import unary_union
from shapely.geometry import LineString, Point

import stroke_text
from assembly.drawing import SETTINGS
from dimensions import read_marks

OPTIONS = SETTINGS["zero_width"]
WIDTH = 0.51


def needed(page, paths=None):
    """True when the page has plenty of strokes but practically none with a width."""
    paths = page.get_drawings() if paths is None else paths
    stroked = [p for p in paths if p.get("color") is not None]
    return len(stroked) > 50 and sum(bool(p.get("width")) for p in stroked) < 0.05 * len(stroked)


def _in(layer, patterns):
    return any(fnmatch((layer or "").upper(), p.upper()) for p in patterns)


def _ends(item):
    return (item[1], item[-1]) if item[0] in "lc" else None


def outlines(paths):
    """Outline strokes by layer name, completed by connected strokes of mixed layers.

    Purchased parts often sit on an axis or default layer. Their strokes form closed chains
    with the outline, while centre lines, hatching and frames do not."""
    step = 0.36

    def key(p):
        return round(p[0] / step), round(p[1] / step)

    main, spare = [], []
    for p in paths:
        if p.get("color") is None or _in(p.get("layer"), OPTIONS["annotation_layers"]):
            continue
        for item in p["items"]:
            if item[0] not in "lc":
                continue
            a, b = _ends(item)
            if _in(p.get("layer"), OPTIONS["outline_layers"]):
                main.append(item)
            elif item[0] == "c" or abs(a.x - b.x) < 0.05 or abs(a.y - b.y) < 0.05:
                spare.append(item)
    if not main:
        return []
    # A spare line may also end in the middle of an outline.
    solid = [i for i in main if i[0] == "l"]
    table = np.array([[*i[1], *i[2]] for i in solid], float).reshape(-1, 4)

    def on_outline(p):
        a, b, c, d = table.T
        length = np.maximum(1e-9, (c - a) ** 2 + (d - b) ** 2)
        t = np.clip(((p.x - a) * (c - a) + (p.y - b) * (d - b)) / length, 0, 1)
        return bool((np.hypot(a + t * (c - a) - p.x, b + t * (d - b) - p.y) < step).any())

    anchored = {}
    while True:
        count = Counter(key(p) for i in spare for p in _ends(i))
        keep = []
        for i in spare:
            good = True
            for p in _ends(i):
                k = key(p)
                if k not in anchored:
                    anchored[k] = len(table) and on_outline(p)
                near = sum(count[k[0] + u, k[1] + v] for u in (-1, 0, 1) for v in (-1, 0, 1))
                good = good and (anchored[k] or near > 1)
            if good:
                keep.append(i)
        if len(keep) == len(spare):
            break
        spare = keep
    # Only chains that touch an outline, or circles inside one, belong to the product.
    owner = {}

    def root(k):
        while owner.setdefault(k, k) != k:
            k = owner[k]
        return k

    for i in spare:
        a, b = (key(p) for p in _ends(i))
        owner[root(a)] = root(b)
    for k in list(owner):
        for u in (-1, 0, 1):
            for v in (-1, 0, 1):
                if (k[0] + u, k[1] + v) in owner:
                    owner[root(k)] = root((k[0] + u, k[1] + v))
    chains = defaultdict(list)
    for i in spare:
        chains[root(key(_ends(i)[0]))].append(i)
    low, high = table.reshape(-1, 2).min(axis=0), table.reshape(-1, 2).max(axis=0)
    ink = unary_union([LineString([i[1], i[2]]) for i in solid])
    for items in chains.values():
        box = np.array([q for i in items for q in i[1:]], float)
        size = np.ptp(box, axis=0)
        touches = any(anchored[key(p)] for i in items for p in _ends(i))
        curved = all(i[0] == "c" for i in items)
        inside = (box.min(axis=0) > low).all() and (box.max(axis=0) < high).all()
        if curved:
            # Detail frames are circles too, but they cross the outline they enclose.
            middle = Point(box.mean(axis=0)).buffer(size.max() / 2 - step)
            if inside and size.max() < 60 and not ink.intersects(middle.exterior):
                main += _circles(items, box, step)
        elif touches and (size < 0.6 * (high - low)).all():
            main += items
    return main


def _circles(items, box, step):
    """Rounded coordinates tear concentric arcs apart. Redraw them as clean circles."""
    centre = (box.min(axis=0) + box.max(axis=0)) / 2
    if abs(np.ptp(box[:, 0]) - np.ptp(box[:, 1])) > 2.5 * step:
        return items
    radii = []
    for i in items:
        middle = (np.array(i[1]) + 3 * np.array(i[2]) + 3 * np.array(i[3]) + np.array(i[4])) / 8
        radii.append(float(np.hypot(*(middle - centre))))
    radii = [np.ptp(box, axis=0).mean() / 2] + [r for r in sorted(radii, reverse=True)]
    kept = [radii[0]]
    if radii[-1] < radii[0] - 1.2 * step:
        kept.append(radii[-1])
    return [("circle", fitz.Point(centre), r) for r in kept]


def _resolution(items):
    """Coordinate step of the converter in points, or zero for exact coordinates."""
    points = np.array([p for i in items if i[0] == "l" for p in i[1:]], float).reshape(-1, 2)
    steps = np.concatenate([np.diff(np.unique(np.round(axis, 2))) for axis in points.T])
    steps = steps[steps > 0.02]
    if len(steps) < 10:
        return 0
    step = float(np.median(np.sort(steps)[: max(5, len(steps) // 2)]))
    regular = np.abs(steps / step - np.round(steps / step)) < 0.08
    return round(step, 3) if step > 0.1 and regular.mean() > 0.9 else 0


def drawn_scale(page, box=None):
    """Sheet scale that most dimension lines agree on, independent of the written ratio."""
    ratios = sorted(
        m.scale * 25.4 / 72 for m in read_marks(page) if float(m.text) > 0 and (m.end - m.start) > 20
    )
    best = max(ratios, key=lambda r: sum(abs(q / r - 1) < 0.015 for q in ratios), default=None)
    group = [q for q in ratios if best and abs(q / best - 1) < 0.015]
    return float(np.median(group)) if len(group) >= 3 else None


def page(source):
    """Add outlines and text to one page. Returns what was found."""
    paths = source.get_drawings()
    items = outlines(paths)
    rows = [r for r in stroke_text.read(paths) if r[3] >= 0.88]
    shape = source.new_shape()
    for i in items:
        if i[0] == "l":
            shape.draw_line(i[1], i[2])
        elif i[0] == "circle":
            shape.draw_circle(i[1], i[2])
        else:
            shape.draw_bezier(*i[1:])
    if items:
        shape.finish(width=WIDTH, color=(0, 0, 0), closePath=False)
        shape.commit()
    for text, (a, b, c, d), vertical, _ in rows:
        length, height = (d - b, c - a) if vertical else (c - a, d - b)
        size = height / 0.72
        size = min(size, 1.15 * size * length / max(1, fitz.get_text_length(text, "helv", size)))
        point = fitz.Point(c, d) if vertical else fitz.Point(a, d)
        source.insert_text(point, text, fontsize=size, rotate=90 if vertical else 0, render_mode=3)
    return {
        "outlines": len(items),
        "words": len(rows),
        "step": _resolution([i for p in paths for i in p["items"]]),
    }


def document(doc):
    """Prepare all affected pages. Returns {page number: findings} and changes doc in memory."""
    found = {}
    for number, p in enumerate(doc, 1):
        if not p.rotation and needed(p):
            found[number] = page(p)
            found[number]["scale"] = drawn_scale(doc[number - 1])
    return found


def code_in(name):
    """Drawing number written in a file name."""
    codes = set(re.findall(r"BP\d{3}-\d{6}-\d{2}", name or ""))
    return codes.pop() if len(codes) == 1 else None
