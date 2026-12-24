"""Check internal strokes and 2D placements independently of the filled outer silhouette."""

import cv2
import numpy as np

from . import coverage
from .drawing import SETTINGS
from .families import feature_edges


def gate(metrics, outer, clashes, parts):
    """Reasons why a result needs review. An empty list means all automatic checks passed."""
    limits = SETTINGS["gate"]
    reasons = []

    def need(value, key, label):
        if value is None:
            reasons.append(f"{label} 계산 불가")
        elif value < limits[key]:
            reasons.append(f"{label} {value:g}% (기준 {limits[key]}%)")

    need(outer, "outer", "정면 외곽")
    if metrics:
        # A plain plate has no inner lines to compare.
        if metrics["stroke"] is not None:
            need(metrics["stroke"], "stroke", "내부선")
        total = metrics["total"]
        if total:
            need(round(100 * (total - len(metrics["missed"])) / total, 1), "placements", "검출 위치")
        need(metrics.get("depth", {}).get("score"), "depth", "측면 높이")
        absent = coverage.count(metrics.get("coverage"))
        if absent:
            reasons.append(f"측면·단면도에만 있는 형상 {absent}곳")
    unknown = [p["id"] for p in parts if p.get("status") == "unknown"]
    if unknown:
        reasons.append(f"높이 미확정 {len(unknown)}개")
    if clashes:
        reasons.append(f"형상 겹침 {len(clashes)}건")
    return reasons


def depth(models, profiles):
    """Share of model edges that are drawn at the same height in a side, plan or section view.

    Front scores cannot see a part at a wrong depth. Returns the total and, per part, the
    share of its front and rear surfaces found in the drawing."""
    tables = {
        p["axis"]: {k: np.array(p[k], float).reshape(-1, 3) for k in ("ends", "faces")}
        for p in profiles or ()
    }
    if not tables or not models:
        return {"score": None, "parts": {}, "shift": [0, 0, 0]}
    # Views start at the left and lower edge of the front view, other engines may not.
    start = np.min([m["bounds"][0] for m in models], axis=0)
    side = [round(max(0.0, -float(v)), 2) if v < -0.5 else 0 for v in start[:2]]
    models = [dict(m, bounds=np.add(m["bounds"], [*side, 0])) for m in models]
    # Other engines may start from another zero depth. Align the largest part first.
    base = max(models, key=lambda m: np.prod(np.subtract(m["bounds"][1], m["bounds"][0])[:2]))
    levels = {round(float(v), 1) for t in tables.values() for v in t["faces"][:, 0]}
    shifts = {0.0} | {round(v - base["bounds"][k][2], 1) for v in levels for k in (0, 1)}
    best = max(shifts, key=lambda s: (_measure([base], tables, s)[0], -abs(s)))
    if best and _measure(models, tables, best)[0] <= _measure(models, tables, 0)[0] + 1:
        best = 0
    score, parts = _measure(models, tables, best)
    return {"score": round(score, 1), "parts": parts, "shift": [*side, float(best)]}


def _measure(models, tables, shift):
    total = matched = 0
    parts = {}
    for m in models:
        low, high = np.array(m["bounds"]) + [0, 0, shift]
        found = []
        for axis, table in tables.items():
            k = 0 if axis == "X" else 1
            checked = [("faces", low[2], low[k], high[k]), ("faces", high[2], low[k], high[k])]
            checked += [("ends", low[k], low[2], high[2]), ("ends", high[k], low[2], high[2])]
            found.append(sum(_drawn(table[kind], at, a, b) for kind, at, a, b in checked) / 4)
        # Views often omit hidden lines, so the clearer direction locates one part.
        parts[m["id"]] = round(100 * max(found))
        weight = np.sqrt(np.hypot(*(high - low)[:2]))
        total += weight
        matched += weight * max(found)
    return 100 * float(matched / total), parts


def _drawn(rows, at, low, high):
    rows = rows[np.abs(rows[:, 0] - at) < 0.5]
    covered, end = 0, low
    for a, b in sorted((max(r[1], low), min(r[2], high)) for r in rows):
        if b > max(a, end):
            covered += b - max(a, end)
            end = b
    return min(1, covered / max(high - low, 0.01))


def _openings(parts):
    """Bounds of holes and recesses. A 2D candidate may be an opening, not a part."""
    result = []
    for p in parts or ():
        if p["plane"] != "XY":
            continue
        for shape in [[h] for h in p["holes"]] + [c["profile"] for c in p.get("cuts", [])]:
            pts = np.array(shape)
            if len(shape) == 1:
                x, y, r = shape[0]
                result.append([x - r, y - r, x + r, y + r])
            else:
                result.append([*pts.min(axis=0), *pts.max(axis=0)])
    return np.array(result).reshape(-1, 4)


def _tiled(bounds, spot, slack):
    """Several touching parts may fill one merged 2D candidate."""
    x, y, u, v = spot
    inside = [
        b
        for b in bounds
        if b[0][0] > x - slack and b[0][1] > y - slack and b[1][0] < u + slack and b[1][1] < v + slack
    ]
    area = sum((b[1][0] - b[0][0]) * (b[1][1] - b[0][1]) for b in inside)
    return len(inside) > 1 and abs(area / ((u - x) * (v - y)) - 1) < 0.12


def compare(models, view, groups, parts=()):
    if not view or "ink" not in view:
        return {}
    ink = view["ink"]
    _h, _w = ink.shape
    scale = view["zoom"] * view["scale"]
    bounds = np.array([m["bounds"] for m in models])
    minimum = bounds[:, 0].min(axis=0)
    maximum = bounds[:, 1].max(axis=0)
    origin = [minimum[0], maximum[1]]
    projected = np.zeros_like(ink)
    candidates = []
    for m in models:
        vertices = np.reshape(m["verts"], (-1, 3))
        xy = np.rint((vertices[:, :2] - origin) * [scale, -scale]).astype(np.int32)
        for a, b in feature_edges(vertices, m["tri"]):
            if not np.array_equal(xy[a], xy[b]):
                cv2.line(projected, tuple(xy[a]), tuple(xy[b]), 255, 1)
        candidates.append((xy.min(axis=0) + xy.max(axis=0)) / 2)
    inside = (
        cv2.erode(
            view["mask"], np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        > 0
    )
    drawn = (ink > 0) & inside
    built = (projected > 0) & inside

    # A two-pixel radius tolerates stroke-width and subpixel registration differences.
    def near(mask):
        return cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    matched = drawn & near(built)
    diff = np.zeros_like(ink)
    diff[drawn] = 1
    diff[built & ~near(drawn)] = 2
    diff[matched] = 3
    colors = np.array([[250, 252, 255], [233, 121, 48], [32, 161, 155], [47, 85, 139]], np.uint8)
    pos = np.array(candidates)
    missed, opened, split = [], [], []
    openings = _openings(parts)
    count = 0
    used = set()
    left, top = view["bounds"][:2]
    for g in groups:
        for ref, x, y, u, v in g["boxes"]:
            center = [((x + u) / 2 - left) * view["zoom"], ((y + v) / 2 - top) * view["zoom"]]
            extent = np.array([u - x, v - y]) * view["zoom"]
            dims = (bounds[:, 1, :2] - bounds[:, 0, :2]) * scale
            # Never match a small feature against the enclosing base plate.
            viable = (np.abs(dims - extent) <= np.maximum(5, extent * 0.35)).all(axis=1)
            distances = np.abs(pos - center) / np.maximum(3, extent * 0.12)
            candidates_here = np.where(viable & (distances <= 1).all(axis=1))[0]
            options = [k for k in candidates_here if k not in used]
            count += 1
            spot = [
                minimum[0] + center[0] / scale - extent[0] / 2 / scale,
                maximum[1] - center[1] / scale - extent[1] / 2 / scale,
                minimum[0] + center[0] / scale + extent[0] / 2 / scale,
                maximum[1] - center[1] / scale + extent[1] / 2 / scale,
            ]
            if options:
                used.add(min(options, key=lambda k: distances[k].sum()))
            elif len(openings) and (np.abs(openings - spot).max(axis=1) < 5 / scale).any():
                opened.append(ref)
            elif _tiled(bounds, spot, 5 / scale):
                split.append(ref)
            else:
                missed.append(ref)
    return {
        "total": count,
        "missed": missed,
        "opened": opened,
        "split": split,
        "stroke": round(100 * float(matched.sum() / drawn.sum()), 1) if drawn.any() else None,
        "image": cv2.imencode(".png", colors[diff][:, :, ::-1])[1].tobytes(),
    }
