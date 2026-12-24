"""Find the front view and every aligned side, plan or section view. No product assumptions.

A view is a connected group of outline strokes. If its height or width in mm equals the
front view, its other axis is depth. Titles, sheet positions and product names are not used.
"""

import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from shapely import get_parts, unary_union
from shapely.geometry import LineString, Polygon, box
from shapely.ops import polygonize

SETTINGS = json.loads(Path(__file__).with_name("settings.json").read_text(encoding="utf8"))
POINTS = 72 / 25.4


def _curve(points, steps=12):
    result = []
    for i in range(steps + 1):
        t = i / steps
        weights = ((1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t**3)
        result.append(tuple(sum(w * p[k] for w, p in zip(weights, points)) for k in (0, 1)))
    return result


def _points(item):
    kind = item[0]
    if kind == "l":
        return [tuple(item[1]), tuple(item[2])]
    if kind == "c":
        return _curve(item[1:])
    if kind == "re":
        r = item[1]
        return [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)]
    if kind == "qu":
        return [tuple(item[1][k]) for k in (0, 1, 3, 2, 0)]
    return []


def strokes(page, line_width):
    """Visible outlines use the configured width and its dominant colour. Grey is hidden.

    The third value tells whether hidden lines were saved as separate dashes. Such lines
    stop short of their corners by up to one gap."""
    drawings = [d for d in page.get_drawings() if d["type"] != "f" and d["color"]]

    def solid(d):
        return d["dashes"] in ("[] 0", "") and abs((d["width"] or 0) - line_width) < 0.035

    colors = Counter()
    for d in drawings:
        if solid(d):
            colors[d["color"]] += len(d["items"])
    if not colors:
        return [], [], False
    main = colors.most_common(1)[0][0]
    low, high = SETTINGS["hidden_gray_range"]
    visible, hidden, broken = [], [], 0
    for d in drawings:
        c = d["color"]
        if solid(d) and c == main:
            target = visible
        elif max(c) - min(c) < 0.05 and low < c[0] < high:
            target = hidden
            broken += len(d["items"]) * (d["dashes"] in ("[] 0", ""))
        else:
            continue
        for item in d["items"]:
            pts = _points(item)
            if len(set(pts)) > 1:
                target.append(pts)
    return visible, hidden, broken > 0.5 * max(1, len(hidden))


def components(visible, rect, zoom=2):
    """Bounds of touching strokes, measured from vector ends rather than pixels."""
    mask = np.zeros((int(rect.height * zoom) + 3, int(rect.width * zoom) + 3), np.uint8)
    pixels = [np.rint(np.array(p) * zoom).astype(np.int32) for p in visible]
    cv2.polylines(mask, pixels, False, 1, 2)
    labels = cv2.connectedComponents(mask)[1]
    boxes = {}
    for pts, px in zip(visible, pixels):
        u, v = np.clip(px[0], 0, [mask.shape[1] - 1, mask.shape[0] - 1])
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        box = (min(xs), min(ys), max(xs), max(ys))
        old = boxes.get(labels[v, u])
        boxes[labels[v, u]] = (*map(min, old[:2], box[:2]), *map(max, old[2:], box[2:])) if old else box
    return list(boxes.values())


def _merge(intervals, gap):
    result = []
    for a, b in sorted(intervals):
        if result and a <= result[-1][1] + gap:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def _rows(lines, along, gap):
    """Collinear strokes as (position, start, end). Dashes are joined up to the gap."""
    rows = []
    for a, d, u, v in lines:
        if along and abs(d - v) < 0.12 and abs(a - u) > 0.2:
            rows.append(((d + v) / 2, min(a, u), max(a, u)))
        if not along and abs(a - u) < 0.12 and abs(d - v) > 0.2:
            rows.append(((a + u) / 2, min(d, v), max(d, v)))
    rows.sort()
    result, current = [], []
    for row in [*rows, None]:
        if current and (row is None or row[0] - current[-1][0] > 0.12):
            at = sum(r[0] for r in current) / len(current)
            result += [(at, a, b) for a, b in _merge([r[1:] for r in current], gap)]
            current = []
        if row:
            current.append(row)
    return result


def _closed(paths, reach=0):
    """Bounded areas between strokes. On a coarse sheet, ends miss a line by up to one step."""
    lines = []
    for p in paths:
        line = LineString(p)
        if line.length <= 0.05:
            continue
        if reach and len(p) == 2 and line.length > 3 * reach:
            (a, b), (c, d) = p
            u, v = (c - a) * reach / line.length, (d - b) * reach / line.length
            line = LineString([(a - u, b - v), (c + u, d + v)])
        lines.append(line)
    return list(polygonize(get_parts(unary_union(lines, grid_size=0.05)))) if lines else []


class Side:
    """One edge view in (along, depth) mm. Rear is zero and depth grows to the viewer."""

    def __init__(
        self, axis, name, visible, hidden, depth, gap, reliable, broken=False, sheet=None, reach=0
    ):
        self.axis, self.name, self.depth, self.reliable = axis, name, depth, reliable
        self.visible, self.hidden, self.gap = visible, hidden, gap
        self.slack = gap if broken else 0
        # Sheet rectangle and the linear map (x0, dx, y0, dy) from view mm to sheet points.
        self.sheet, self.reach = sheet, reach
        self.index()

    def index(self):
        def flat(paths):
            return [(*a, *b) for p in paths for a, b in pairwise(p)]

        shown, dashed = flat(self.visible), flat(self.hidden)

        def both(along):
            rows = _rows(shown, along, 0.15) + _rows(dashed, along, self.gap)
            lines = [(b, a, c, a) if along else (a, b, a, c) for a, b, c in rows]
            return [tuple(round(v, 2) for v in r) for r in _rows(lines, along, 0.15)]

        self.ends, self.faces = both(False), both(True)
        self._regions = self._outline = None
        curved = [LineString(p) for p in self.visible + self.hidden if len(p) > 5]
        self.circles = []
        for f in polygonize(get_parts(unary_union(curved, grid_size=0.05))) if curved else []:
            found = circle(f.exterior.coords)
            if found:
                self.circles.append(found)

    @property
    def regions(self):
        """Closed areas of the view in (along, depth) mm."""
        if self._regions is None:
            self._regions = _closed(self.visible, self.reach)
        return self._regions

    @property
    def outline(self):
        """Everything covered by material in this view."""
        if self._outline is None:
            self._outline = unary_union([Polygon(f.exterior).buffer(0.02) for f in self.regions])
        return self._outline

    def body(self, size):
        """Depth range that fills the whole length. Ports and blocks reach further only locally."""
        levels = sorted(
            {round(f[0], 1) for f in self.faces if f[2] - f[1] > 3} | {0, round(self.depth, 1)}
        )
        ranges = []
        for a, b in pairwise(levels):
            if b - a < 0.3:
                filled = bool(ranges) and abs(ranges[-1][1] - a) < 0.2
            else:
                middle = box(-1, (a + b) / 2 - 0.1, size + 1, (a + b) / 2 + 0.1)
                filled = self.outline.intersection(middle).area > 0.9 * 0.2 * size
            if filled and ranges and abs(ranges[-1][1] - a) < 0.05:
                ranges[-1][1] = b
            elif filled:
                ranges.append([a, b])
        return tuple(max(ranges, key=lambda r: r[1] - r[0])) if ranges else None

    def transform(self, flip, offset):
        def move(paths):
            return [[(a, (self.depth - d if flip else d) + offset) for a, d in p] for p in paths]

        self.visible, self.hidden = move(self.visible), move(self.hidden)
        if self.sheet:
            rect, steps = self.sheet
            k = 0 if self.axis == "Y" else 2
            start, step = steps[k : k + 2]
            steps = list(steps)
            steps[k : k + 2] = (
                (start + step * (self.depth + offset), -step) if flip else (start - step * offset, step)
            )
            self.sheet = rect, steps
        self.index()

    def _corner(self, at, faces, direction):
        """Extend a dash to the next surface. Leave it when it already ends on one."""
        steps = [(f[0] - at) * direction for f in faces]
        if any(abs(v) < 0.4 for v in steps):
            return at
        return at + direction * min((v for v in steps if 0 < v < self.slack), default=0)

    def intervals(self, low, high):
        """Depth ranges bounded by strokes at both ends of one front feature."""
        tol, slack = SETTINGS["coordinate_tolerance_mm"], max(self.slack, 0.6 + 0.02 * (high - low))
        left = [e for e in self.ends if abs(e[0] - low) < tol]
        right = [e for e in self.ends if abs(e[0] - high) < tol]
        if not left or not right:
            return []
        faces = [f for f in self.faces if f[1] < low + slack and f[2] > high - slack]
        result = []
        for _, a, b in left:
            for _, c, d in right:
                lo, hi = max(a, c), min(b, d)
                if self.slack and hi > lo:
                    lo, hi = self._corner(lo, faces, -1), self._corner(hi, faces, 1)
                if hi - lo < 0.8:
                    continue
                levels = [f for f in faces if lo - 0.4 < f[0] < hi + 0.4]
                closed = [any(abs(f[0] - v) < 0.4 for f in levels) for v in (lo, hi)]
                inner = sorted(
                    {
                        round(f[0], 1)
                        for f in levels
                        if lo + 0.8 < f[0] < hi - 0.8 and f[1] < low + 1 and f[2] > high - 1
                    }
                )
                result.append((round(lo, 1), round(hi, 1), all(closed), inner))
        return result


def spanning(sides, shape_bounds):
    """Depth levels drawn continuously across the whole contour."""
    a, b, c, d = shape_bounds
    return [
        round(level, 1)
        for s in sides
        for lo, hi in [(a, c) if s.axis == "X" else (b, d)]
        for level, u, v in s.faces
        if u < lo + max(1, s.slack) and v > hi - max(1, s.slack)
    ]


def circle(coords):
    """Return centre and radius if every vertex lies on one circle."""
    pts = np.array(coords)[:-1]
    if len(pts) < 12:
        return None
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
    radius = np.hypot(*(pts - centre).T)
    r = float(radius.max())
    # Corners of a rectangle also share one circumscribed circle.
    if max(abs(v - 2 * r) for v in np.ptp(pts, axis=0)) > max(0.3, 0.02 * r):
        return None
    # Chords of a flattened curve bow inwards, so vertices are the reliable measure.
    if r < 0.2 or r - radius.min() > max(0.12, 0.012 * r):
        return None
    return round(float(centre[0]), 2), round(float(centre[1]), 2), round(r, 2)


def _agreement(side, reference, flip, offset):
    """Share of long depth levels also drawn in a view whose direction is already known."""
    total, matched = 0, 0
    for d, a, b in side.faces:
        level = (side.depth - d if flip else d) + offset
        total += b - a
        if any(
            abs(level - r[0]) < 0.3 and min(b, r[2]) - max(a, r[1]) > 0.3 * (b - a) for r in reference
        ):
            matched += b - a
    return matched / max(total, 1)


def _register(sides, size):
    """Put all edge views on one depth axis.

    Projection position gives a first direction. Sections can look the other way, so the
    depth range of the complete outline, shared by every view, takes the deciding vote."""
    ranges = {}
    for s in sides:
        found = s.body(size[0] if s.axis == "X" else size[1])
        if found:
            ranges[id(s)] = found
    voters = [s for s in sides if id(s) in ranges]
    if not voters:
        return

    def distance(p, q):
        return abs(p[0] - q[0]) + abs(p[1] - q[1])

    def support(s):
        mine = ranges[id(s)]
        votes = sum((1.5 if o.reliable else 1) / (1 + distance(mine, ranges[id(o)])) for o in voters)
        return votes + (1 if s.reliable else 0)

    base = max(voters, key=support)
    target = ranges[id(base)]
    for s in sides:
        if s is base:
            continue
        gap = round(base.depth - s.depth, 2)
        reference = [f for o in sides if o is base or o.axis == s.axis and o is not s for f in o.faces]

        def score(trial):
            flip, offset = trial
            value = 0.5 * _agreement(s, reference, flip, offset) if s.axis == base.axis else 0
            if id(s) in ranges:
                a, b = ranges[id(s)]
                a, b = (s.depth - b, s.depth - a) if flip else (a, b)
                value += 2 / (1 + distance((a + offset, b + offset), target))
            return value + 0.2 * (not flip) * (1 + s.reliable) + 0.05 * (offset == 0)

        trials = [(f, o) for f in (False, True) for o in (0, gap)]
        if id(s) in ranges:
            a, b = ranges[id(s)]
            starts = {False: a, True: s.depth - b}
            size = b - a
            if all(distance((starts[f] + o, starts[f] + o + size), target) > 3 for f, o in trials):
                # A partial section is shorter than the other views at both ends.
                trials += [(f, round(target[0] - v, 2)) for f, v in starts.items()]
        best = max(trials, key=score)
        if best != (False, 0):
            s.transform(*best)


def read(pages, config):
    """Return the front outline strokes and registered side views from all pages."""
    scale = config.get("scale")
    if not scale:
        return None, "축척을 찾지 못했습니다."
    front, sides, notes = None, [], []
    tol = SETTINGS["view_tolerance_mm"]
    # All tolerances expect exact coordinates. A coarse sheet is measured in larger units so
    # that one coordinate step stays within them. general.reconstruct converts back to mm.
    step = config.get("coordinate_step") or 0
    coarse = max(1, step / (scale * POINTS) / SETTINGS["coarse_step_mm"])
    if coarse > 1:
        error = step / (scale * POINTS)
        notes.append(f"PDF 좌표 간격이 거칠어 3D 치수에 ±{error:.1f} mm 오차가 있습니다.")
    for number, page in enumerate(pages):
        visible, hidden, broken = strokes(page, config["line_width"])
        if not visible:
            notes.append(f"{number + 1}번째 쪽에서 외형선을 찾지 못했습니다.")
            continue
        rect = page.rect
        boxes = components(visible, rect)
        if number == 0:
            a, b, c, d = config["roi"]
            inside = [
                q
                for q in boxes
                if a * rect.width < (q[0] + q[2]) / 2 < c * rect.width
                and b * rect.height < (q[1] + q[3]) / 2 < d * rect.height
                and q[2] - q[0] < 0.95 * rect.width
            ]
            if not inside:
                return None, "정면도의 연결된 외곽을 찾지 못했습니다."
            home = max(inside, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))
            unit = scale * POINTS * coarse
            width, height = (home[2] - home[0]) / unit, (home[3] - home[1]) / unit
            front = {"unit": unit, "box": home, "size": (width, height), "coarse": coarse}
            front["reach"] = 1.1 * SETTINGS["coarse_step_mm"] if coarse > 1 else 0
        else:
            # Another sheet can use another scale. Accept a written ratio only when the
            # complete front outline has the same size in both directions.
            ratios = {
                int(a) / int(b) for a, b in re.findall(r"\b(\d+)/([1-9]\d*)\b", page.get_text())
            } | {scale}
            fits = [
                (
                    max(
                        abs((q[2] - q[0]) / r / POINTS / coarse / width - 1),
                        abs((q[3] - q[1]) / r / POINTS / coarse / height - 1),
                    ),
                    r,
                    q,
                )
                for r in ratios
                if r
                for q in boxes
            ]
            error, ratio, home = min(fits, default=(1, 1, None))
            if error > 0.004:
                notes.append(f"{number + 1}번째 쪽에는 같은 크기의 정면도가 없습니다.")
                continue
            unit = ratio * POINTS * coarse
        if number == 0:
            front["paths"], front["hidden"] = _inside(visible, home), _inside(hidden, home)
        third = SETTINGS["projection"] == "third" and not re.search(
            r"\b1st\s*(PROJ|ANGLE)", page.get_text(), re.IGNORECASE
        )
        for q in boxes:
            if q == home:
                continue
            w, h = (q[2] - q[0]) / unit, (q[3] - q[1]) / unit
            limit = SETTINGS["max_side_depth_ratio"] * max(width, height)
            if abs(h - height) < tol and 3 < w < limit and abs(w - width) > tol:
                axis, after, depth = "Y", q[0] > home[2], w
                aligned = abs(q[1] - home[1]) < 1 and (after or q[2] < home[0])
            elif abs(w - width) < tol and 3 < h < limit and abs(h - height) > tol:
                axis, after, depth = "X", q[1] > home[3], h
                aligned = abs(q[0] - home[0]) < 1 and (after or q[3] < home[1])
            else:
                continue
            forward = after == third

            def local(paths):
                result = []
                for p in _inside(paths, q):
                    if axis == "Y":
                        result.append(
                            [
                                ((q[3] - y) / unit, ((q[2] - x) if forward else (x - q[0])) / unit)
                                for x, y in p
                            ]
                        )
                    else:
                        result.append(
                            [
                                ((x - q[0]) / unit, ((q[3] - y) if forward else (y - q[1])) / unit)
                                for x, y in p
                            ]
                        )
                return result

            if axis == "Y":
                steps = [q[2], -unit, q[3], -unit] if forward else [q[0], unit, q[3], -unit]
            else:
                steps = [q[0], unit, q[3], -unit] if forward else [q[0], unit, q[1], unit]
            sides.append(
                Side(
                    axis,
                    number + 1,
                    local(visible),
                    local(hidden),
                    depth,
                    SETTINGS["hidden_gap_pt"] / unit,
                    aligned,
                    broken,
                    (q, steps),
                    front["reach"],
                )
            )
    if not front:
        return None, "대표 페이지에서 정면도를 찾지 못했습니다."
    _register(sides, front["size"])
    if not sides:
        notes.append("정면과 높이 또는 폭이 같은 측면도·평면도·단면도를 찾지 못했습니다.")
    return {"front": front, "sides": sides, "notes": notes}, ""


def _inside(paths, box, margin=0.7):
    a, b, c, d = box
    return [
        p
        for p in paths
        if all(a - margin <= x <= c + margin and b - margin <= y <= d + margin for x, y in p)
    ]


def faces(front):
    """Every bounded region of the front view in mm, with the lower left corner at zero."""
    left, _, _, bottom = front["box"]
    unit = front["unit"]
    paths = [[((x - left) / unit, (bottom - y) / unit) for x, y in p] for p in front["paths"]]
    return _closed(paths, front.get("reach", 0))
