"""Product-independent reconstruction: front contour + depth range = extruded part or cut.

Each closed front contour is looked up in every registered side, plan and section view.
Strokes at both of its ends give its depth range. A range inside existing material is a
recess or opening; a range outside it is an attached part. A contour without any depth
evidence is kept with an assumed height and marked unknown, never silently dropped.
"""

from collections import Counter
from itertools import pairwise
from math import hypot

from shapely import get_parts, unary_union
from shapely.geometry import Point, Polygon, box

from . import drawing, sideview
from .profiles import part

CONFIRMED, SINGLE, ASSUMED, UNKNOWN = "confirmed", "single", "assumed", "unknown"
STATUS = {
    CONFIRMED: "두 방향 확인",
    SINGLE: "한 방향 확인",
    ASSUMED: "가정",
    UNKNOWN: "미확정",
}


class Shape:
    def __init__(self, polygon):
        self.round = drawing.circle(polygon.exterior.coords)
        # A tenth of a millimetre keeps rounded pockets light enough for solid operations.
        self.polygon = Polygon(polygon.exterior).simplify(0.1)
        self.bounds = polygon.bounds
        a, b, c, d = self.bounds
        self.size = (c - a, d - b)
        self.center = ((a + c) / 2, (b + d) / 2)
        self.area = self.polygon.area
        self.rectangular = self.area > 0.985 * self.size[0] * self.size[1]

    def profile(self):
        if self.round:
            return [list(self.round)]
        return [[round(x, 2), round(y, 2)] for x, y in list(self.polygon.exterior.coords)[:-1]]

    def family(self):
        return (*(round(v) for v in self.size), bool(self.round))


class Solid:
    """A part under construction. Cuts are depth ranges over a contour."""

    def __init__(self, shape, low, high, status, why, plane="XY", profile=None, span=None):
        self.shape, self.low, self.high = shape, low, high
        self.status, self.why = status, why
        self.plane, self.profile, self.span = plane, profile, span
        self.cuts, self.bores, self.marks, self.openings = [], [], [], []

    def occupied(self, shape):
        """Material remaining directly above and below a contour."""
        if self.plane != "XY" or not _covers(self.shape, shape):
            return []
        ranges = [(self.low, self.high)]
        for region, lo, hi in self.cuts:
            if _covers(region, shape):
                ranges = _subtract(ranges, lo, hi)
        return ranges

    def touches(self, shape, low, high):
        return (
            self.plane == "XY"
            and low < self.high
            and high > self.low
            and self.shape.polygon.intersection(shape.polygon).area > 0.5
        )


def _covers(outer, inner):
    if outer is inner:
        return True
    return outer.polygon.intersection(inner.polygon).area > 0.97 * inner.area


def _subtract(ranges, low, high):
    result = []
    for a, b in ranges:
        result += [(u, v) for u, v in ((a, min(b, low)), (max(a, high), b)) if v - u > 0.05]
    return result


def _union(ranges, gap=-0.1):
    result = []
    for a, b in sorted(ranges):
        if result and a <= result[-1][1] + gap:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def _small(front):
    """Smallest modelled feature. A small bracket needs a finer limit than a large plate."""
    if front.get("coarse", 1) > 1:
        return 4 * drawing.SETTINGS["coarse_step_mm"]
    return min(drawing.SETTINGS["min_feature_mm"], 0.1 * min(front["size"]))


def contours(front):
    """Body, other outlines by size, tiny outlines and the tray interior if there is one."""
    regions = drawing.faces(front)
    small = _small(front)
    shapes, tiny = [], []

    def add(polygon):
        shape = Shape(Polygon(polygon))
        target = tiny if min(shape.size) < small else shapes
        for other in target:
            if max(abs(a - b) for a, b in zip(shape.bounds, other.bounds)) < 0.15 and (
                abs(shape.area - other.area) < 0.01 * shape.area
            ):
                return None
        target.append(shape)
        return shape

    if not regions:
        return [], [], None
    width = max(f.bounds[2] for f in regions) - min(f.bounds[0] for f in regions)
    height = max(f.bounds[3] for f in regions) - min(f.bounds[1] for f in regions)
    spans = [
        (f, (f.bounds[2] - f.bounds[0]) / width, (f.bounds[3] - f.bounds[1]) / height) for f in regions
    ]
    # Weld seams can divide the whole plate into panels that reach only in one direction.
    large = (
        [f for f, u, v in spans if min(u, v) > 0.6]
        or [f for f, u, v in spans if max(u, v) > 0.25]
        or [max(regions, key=lambda f: Polygon(f.exterior).area)]
    )
    # Projecting ports lie outside this envelope. Pieces of an interrupted rim lie inside.
    envelope = unary_union([Polygon(f.exterior) for f in large]).envelope.buffer(0.1)
    merged = unary_union([Polygon(f.exterior).buffer(0.02) for f in regions if envelope.covers(f)])
    merged = max(get_parts(merged), key=lambda p: p.area).buffer(-0.02, join_style="mitre")
    if merged.geom_type != "Polygon":
        merged = max(get_parts(merged), key=lambda p: p.area)
    root = Polygon(merged.exterior)
    body = add(root.exterior)
    # Removing every region on the outer edge leaves the whole tray interior, including
    # brackets that touch its wall. A plain plate has no such remainder.
    edge = [f.buffer(0.02) for f in regions if f.distance(root.exterior) < 0.1]
    remainder = root.difference(unary_union(edge))
    rest = max(get_parts(remainder), key=lambda p: p.area, default=None)
    if rest is not None and rest.area < 0.5 * root.area < remainder.area:
        # Narrow weld seams run through the rim and cut the interior into panels.
        joined = remainder.buffer(0.6 * small, join_style="mitre").buffer(
            -0.6 * small, join_style="mitre"
        )
        rest = max(get_parts(joined), key=lambda p: p.area)
    inner = None
    if rest is not None and rest.geom_type == "Polygon" and rest.area > 0.5 * root.area:
        hollow = Polygon(rest.exterior).buffer(0.02, join_style="mitre")
        inner = add(hollow.exterior)
    for f in regions:
        filled = Polygon(f.exterior)
        if inner and 0.75 * inner.area < filled.area:
            continue
        add(filled.exterior)
    others = sorted((s for s in shapes if s not in (body, inner)), key=lambda s: -s.area)
    return [body, *others], tiny, inner


def outline_depth(shape, sides):
    """Depth range that the body fills over its whole length, agreed by most views."""
    a, b, c, d = shape.bounds
    found = [(s.axis, r) for s in sides for r in [s.body(c - a if s.axis == "X" else d - b)] if r]
    if found:
        best = max(
            (r for _, r in found),
            key=lambda r: (
                sum(abs(r[0] - q[0]) + abs(r[1] - q[1]) < 1.5 for _, q in found),
                r[1] - r[0],
            ),
        )
        axes = {axis for axis, q in found if abs(best[0] - q[0]) + abs(best[1] - q[1]) < 1.5}
        other = [q for axis, q in found if axis not in axes]
        shared = [(max(best[0], q[0]), min(best[1], q[1])) for q in other]
        shared = [q for q in shared if q[1] - q[0] > 0.8 and q[1] - q[0] < 0.6 * (best[1] - best[0])]
        if len(axes) == 1 and shared:
            # A rib along one side fills that view. The plate itself fills both directions.
            return [max(shared, key=lambda q: q[1] - q[0])], CONFIRMED, shared
        return [best], CONFIRMED if len(axes) == 2 else SINGLE, []
    rows = {
        axis: [r[:2] for s in sides if s.axis == axis for r in s.intervals(low, high) if r[2]]
        for axis, low, high in (("X", a, c), ("Y", b, d))
    }
    ranges = _union(rows["X"] + rows["Y"])
    if not ranges:
        return (*evidence(shape, sides)[:2], [])
    largest = max(ranges, key=lambda r: r[1] - r[0])
    return [largest], CONFIRMED if rows["X"] and rows["Y"] else SINGLE, []


def evidence(shape, sides):
    """Depth ranges supported by the X views and the Y views, then by both together."""
    a, b, c, d = shape.bounds
    found, every = {}, {}
    for axis, low, high in (("X", a, c), ("Y", b, d)):
        rows = [r for s in sides if s.axis == axis for r in s.intervals(low, high)]
        closed = [r for r in rows if r[2]]
        every[axis] = _union([r[:2] for r in rows])
        rows = closed or rows
        found[axis] = _union([r[:2] for r in rows])
    shared = []
    for p in found["X"]:
        for q in found["Y"]:
            if min(p[1], q[1]) - max(p[0], q[0]) > 0.8:
                shared.append((max(p[0], q[0]), min(p[1], q[1])))
    # Other parts can interrupt an edge in one view. Matching outer ends restore it.
    for one, two in (("X", "Y"), ("Y", "X")):
        for p in found[one]:
            pieces = [q for q in every[two] if q[0] > p[0] - 0.6 and q[1] < p[1] + 0.6]
            if pieces and abs(pieces[0][0] - p[0]) < 0.6 and abs(pieces[-1][1] - p[1]) < 0.6:
                shared.append(p)
    if shared:
        shared = _union(shared)
        spare = [
            r
            for r in found["X"] + found["Y"]
            if all(r[0] > q[1] - 0.1 or r[1] < q[0] + 0.1 for q in shared)
        ]
        return shared, CONFIRMED, spare
    single = found["X"] or found["Y"]
    return single, SINGLE if single else UNKNOWN, []


def _floor(low, high, levels, others):
    """Find the plate between two depth levels of a tray.

    Attached parts start at the plate surface and openings span exactly its thickness,
    so the other contours decide between all possible layers."""
    marks = [low]
    for v in sorted(levels):
        if v - marks[-1] > 0.8 and v < high - 0.8:
            marks.append(v)
    marks.append(high)
    layers = [(a, b) for k, a in enumerate(marks) for b in marks[k + 1 :] if (a, b) != (low, high)]
    if not layers:
        return None

    def score(layer):
        a, b = layer
        votes = 0
        for lo, hi in others:
            votes += (abs(lo - b) < 0.5) + (abs(hi - a) < 0.5)
            votes += 1.5 * (abs(lo - a) < 0.5 and abs(hi - b) < 0.5)
        return votes, a - b

    return max(layers, key=score)


def _hidden_outline(shape, low, high, sides):
    """Outer edge of a part seen only through an opening, or an opening seen under a ring."""
    grow = []
    for axis, a, b in (
        ("X", shape.bounds[0], shape.bounds[2]),
        ("Y", shape.bounds[1], shape.bounds[3]),
    ):
        options = Counter()
        for s in sides:
            if s.axis != axis:
                continue
            ends = [e for e in s.ends if e[1] < low + 0.5 and e[2] > high - 0.5]
            for e in ends:
                t = a - e[0]
                if t > 0.8 and any(abs(f[0] - b - t) < 0.3 for f in ends):
                    options[round(t, 1)] += 1
        grow.append(min(options) if options else None)
    if shape.round:
        grow = [g for g in grow if g]
        return (
            Shape(Point(shape.center).buffer(shape.round[2] + min(grow), quad_segs=24))
            if grow
            else None
        )
    if None in grow:
        return None
    a, b, c, d = shape.bounds
    return Shape(box(a - grow[0], b - grow[1], c + grow[0], d + grow[1]))


def _walls(solid, sides):
    """Parallel inner lines on both ends of a tall block reveal a hollow welded box."""
    height = solid.high - solid.low
    result = []
    for axis, k in (("X", 0), ("Y", 1)):
        a, b = solid.shape.bounds[k], solid.shape.bounds[k + 2]
        limit = min(0.2 * min(solid.shape.size), 0.5 * height)
        options = set()
        for s in sides:
            if s.axis != axis:
                continue
            ends = [e[0] for e in s.ends if min(e[2], solid.high) - max(e[1], solid.low) > 0.6 * height]
            options |= {
                round(e - a, 1)
                for e in ends
                if 2 < e - a < limit and any(abs(b - e + a - f) < 0.3 for f in ends)
            }
        result.append(min(options, default=None))
    return result


def _length(shape, sides, axis):
    """Closed depth ranges in the views that show a lying cylinder as a rectangle."""
    k = 0 if axis == "Y" else 1
    low, high = shape.bounds[k], shape.bounds[k + 2]
    return [r[:2] for s in sides if s.axis != axis for r in s.intervals(low, high) if r[2]]


def _lying(shapes, known, sides):
    """Round parts lying on their side. The round view often shows only one of two equal ports."""
    result = {id(s): _cylinder(s, known[id(s)][0], sides) for s in shapes}
    for s in shapes:
        for q in shapes:
            found = result[id(q)]
            if result[id(s)] or not found or s.family() != q.family():
                continue
            axis, _, depth, radius, bore = found
            if any(
                abs(a - depth + radius) < 0.6 and abs(b - depth - radius) < 0.6
                for a, b in _length(s, sides, axis)
            ):
                result[id(s)] = axis, round(s.center[1 if axis == "Y" else 0], 2), depth, radius, bore
    return result


def _cylinder(shape, ranges, sides):
    """A rectangle that is a circle in the perpendicular view lies on its side."""
    if not shape.rectangular:
        return None
    x, y = shape.center
    for axis, centre, width in (("Y", y, shape.size[1]), ("X", x, shape.size[0])):
        for s in sides:
            for a, d, r in s.circles if s.axis == axis else ():
                if abs(a - centre) > 0.4 or abs(2 * r - width) > 0.6:
                    continue
                # The round view itself can only mislead here: its strokes are short chords.
                length = _length(shape, sides, axis)
                if (ranges or length) and not any(
                    abs(lo - d + r) < 1 and abs(hi - d - r) < 1 for lo, hi in ranges + length
                ):
                    continue
                bores = [q[2] for q in s.circles if hypot(q[0] - a, q[1] - d) < 0.2 and q[2] < 0.97 * r]
                return axis, round(centre, 2), d, round(width / 2, 2), max(bores, default=0)
    # A section often shows only a part of the round end.
    for axis, centre, width in (("Y", y, shape.size[1]), ("X", x, shape.size[0])):
        for lo, hi in ranges:
            if abs(hi - lo - width) > 0.8:
                continue
            for s in sides:
                drawn = (
                    sideview.arcs(s.visible + s.hidden, centre, (lo + hi) / 2) if s.axis == axis else {}
                )
                if any(abs(r - width / 2) < 0.6 and share > 0.25 for r, share in drawn.items()):
                    bores = [r for r, share in drawn.items() if share > 0.3 and r < 0.47 * width]
                    return (
                        axis,
                        round(centre, 2),
                        (lo + hi) / 2,
                        round(width / 2, 2),
                        max(bores, default=0),
                    )
    return None


class Builder:
    def __init__(self, sides):
        self.sides, self.solids, self.notes = sides, [], []

    def occupied(self, shape):
        return _union([r for s in self.solids for r in s.occupied(shape)], 0.05)

    def carve(self, shape, low, high):
        done = False
        if shape.round and shape.round[2] < 0.5:
            return False
        for s in self.solids:
            material = s.occupied(shape)
            edge = s.shape.polygon.exterior.buffer(0.1).intersection(shape.polygon.exterior).length
            for a, b in material:
                lo, hi = max(a, low), min(b, high)
                if edge > 2 and len(material) == 1 and lo - a < 0.5 and b - hi < 0.5:
                    # Nothing would be left up to the outer edge, but the outline shows material
                    # there. An interrupted rim of full height is the body itself.
                    done = True
                elif hi - lo > 0.2:
                    # Remove slivers left by chamfers between recorded depth levels.
                    s.cuts.append((shape, a if lo - a < 0.5 else lo, b if b - hi < 0.5 else hi))
                    done = True
        return done

    def add(self, shape, low, high, status, why, **options):
        solid = Solid(shape, round(low, 2), round(high, 2), status, why, **options)
        self.solids.append(solid)
        return solid

    def place(self, shape, low, high, status):
        """Decide between a recess, an inserted part and an attached part."""
        material = self.occupied(shape)
        for s in self.solids[1:]:
            tube = s.shape.round if s.plane == "XY" and not s.cuts else None
            if (
                tube
                and shape.round
                and hypot(tube[0] - shape.round[0], tube[1] - shape.round[1]) < 0.3
                and 0.7 * tube[2] < shape.round[2] < 0.99 * tube[2]
                and min(high, s.high) - max(low, s.low)
                > (0.6 if s.high - s.low > tube[2] else 0.9) * (s.high - s.low)
            ):
                return self.carve(shape, min(low, s.low), max(high, s.high))
        inside = sum(max(0, min(b, high) - max(a, low)) for a, b in material)
        if inside > 0.85 * (high - low):
            return self.carve(shape, low, high)
        enclosing = [
            (s, c)
            for s in self.solids
            for c in s.cuts
            if s.plane == "XY"
            and c[0] is not shape
            and _covers(c[0], shape)
            and abs(c[1] - low) < 0.4
            and abs(c[2] - high) < 0.4
        ]
        if enclosing:
            # Material left standing inside a recess of exactly the same depth.
            solid, cut = min(enclosing, key=lambda v: v[1][0].area)
            if shape.area > 0.85 * cut[0].area:
                solid.cuts.remove(cut)
                self.notes.append("폭이 좁은 홈 1곳을 생략했습니다.")
            else:
                self.add(shape, low, high, status, "오목부 안의 돌출 · 본체 일체 가능")
            return True
        if not material:
            # A pipe passes through its opening. Anything wholly behind it is a hidden frame.
            passed = [
                min(b, high) - max(a, low)
                for s in self.solids
                if s.plane == "XY" and _covers(s.shape, shape)
                for a, b in [(s.low, s.high)]
            ]
            if passed and max(passed) < 0.5:
                outer = _hidden_outline(shape, low, high, self.sides)
                if not outer:
                    return False
                frame = self.add(outer, low, high, status, "개구 뒤쪽 틀 · 숨은선의 바깥 외곽")
                for other in self.solids[:-1]:
                    if other.touches(outer, low, high):
                        other.cuts.append((outer, max(low, other.low), min(high, other.high)))
                frame.cuts.append((shape, low, high))
                return True
            around = [
                c[0].area
                for s in self.solids
                for c in s.cuts
                if s.plane == "XY" and _covers(c[0], shape)
            ]
            if around and shape.area < 0.8 * min(around):
                # A smaller edge floating in a hole belongs to something not yet identified.
                return False
            self.add(shape, low, high, status, "개구를 지나는 부재" if passed else "측면 윤곽")
            return True
        why = "높이 범위"
        if inside > 0.5:
            self.carve(shape, low, high)
        else:
            below = [b for a, b in material if b <= low + 0.5]
            above = [a for a, b in material if a >= high - 0.5]
            gaps = ([(low - max(below), 0)] if below else []) + (
                [(min(above) - high, 1)] if above else []
            )
            gap, end = min(gaps, default=(0, 0))
            if gap > 1:
                status, why = ASSUMED, "보이는 단차를 접촉면까지 연장"
            if end:
                high = min(above)
            elif below:
                low = max(below)
        self.add(shape, low, high, status, why)
        return True

    def opening_below(self, shape, low):
        """Section views show the bore under a ring, often wider than the visible one."""
        material = [r for r in self.occupied(shape) if abs(r[1] - low) < 0.5]
        if not material or not shape.round:
            return
        a, b = material[-1]
        x, y, r = shape.round
        if any(
            cut.round
            and hypot(cut.center[0] - x, cut.center[1] - y) < 0.5
            and lo < b - 0.1
            and hi > a + 0.1
            and cut.round[2] < r
            for s in self.solids
            for cut, lo, hi in s.cuts
        ):
            return
        widths = set()
        for s in self.sides:
            centre = x if s.axis == "X" else y
            ends = [e[0] for e in s.ends if e[1] < a + 0.5 and e[2] > b - 0.5]
            for e in ends:
                half = centre - e
                if 0.9 * r < half < 1.25 * r and any(abs(f - centre - half) < 0.3 for f in ends):
                    widths.add(round(half, 1))
        if widths:
            hole = Shape(Point(x, y).buffer(min(widths, key=lambda w: abs(w - r)), quad_segs=24))
            self.carve(hole, a, b)


def _separate(shapes, places):
    """Split an L or T outline when complete 2D detections account for all of its area."""
    result = []
    for s in shapes:
        pts = list(s.polygon.exterior.coords)
        if (
            s.rectangular
            or s.round
            or any(min(abs(a - c), abs(b - d)) > 0.1 for (a, b), (c, d) in pairwise(pts))
        ):
            result.append(s)
            continue
        boxes = []
        for p in places:
            snapped = [min((q[k % 2] for q in pts), key=lambda v: abs(v - p[k])) for k in range(4)]
            snapped = [v if abs(v - p[k]) < 2.5 else p[k] for k, v in enumerate(snapped)]
            area = box(*p)
            if area.area < 0.985 * s.area and s.polygon.buffer(2.5, join_style="mitre").covers(area):
                boxes.append(snapped)
        # A partly shared edge leaves one corner without a vertex. Its size is in the family.
        total = unary_union([box(*q) for q in boxes]).area if len(boxes) > 1 else 0
        if abs(total - s.area) < 0.06 * s.area:
            result += [Shape(box(*q)) for q in boxes]
        else:
            result.append(s)
    return result


def solve(view, places=()):
    """Return solids and notes for registered views."""
    front, sides = view["front"], view["sides"]
    shapes, tiny, inner = contours(front)
    if not shapes:
        return [], ["정면에서 닫힌 윤곽을 찾지 못했습니다."]
    shapes = shapes[:1] + _separate(shapes[1:], places)
    known = {id(s): evidence(s, sides) for s in shapes}
    builder = Builder(sides)
    body, rest = shapes[0], shapes[1:]
    ranges, status, flat = outline_depth(body, sides)
    if not ranges:
        # Keep the plan usable even when the sheet has no side view at all.
        depths = [s.depth for s in sides]
        high = min(depths) if depths else max(1, round(min(body.size) * 0.02))
        ranges, status = [(0, high)], UNKNOWN
    low, high = ranges[0][0], ranges[-1][1]
    builder.add(body, low, high, status, "정면 외곽 · 테두리 일체 가정")
    if inner:
        others = [r for s in rest for r in known[id(s)][0]]
        levels = [v for v in drawing.spanning(sides, inner.bounds) if low < v < high]
        plate = _floor(low, high, levels, others)
        if plate:
            for a, b in ((low, plate[0]), (plate[1], high)):
                if b - a > 0.8:
                    builder.carve(inner, a, b)
        elif not flat:
            builder.notes.append(
                "정면 안쪽 윤곽의 깊이를 찾지 못해 본체를 속이 찬 형상으로 두었습니다."
            )
    floor = builder.occupied(rest[0]) if rest else []
    thickness = min((b - a for a, b in floor), default=high - low)
    sizes = {}
    for s in rest:
        if known[id(s)][0]:
            sizes.setdefault(s.family(), known[id(s)])
    skipped, seams = [], []
    edges = unary_union([q.polygon.exterior for q in (body, inner) if q])
    edges = edges.buffer(max(0.5, 1.5 * front.get("reach", 0)))
    round_parts = _lying(rest, known, sides)
    for s in rest:
        ranges, status, spare = known[id(s)]
        # A contour visible from the front needs a front side surface. Detail views of
        # parts repeated on the back otherwise hide the single-view front evidence.
        if ranges and floor and all(b < floor[0][0] + 0.5 for _, b in ranges):
            ranges = ranges + [r for r in spare if r[0] > floor[-1][1] - 0.5]
        lying = round_parts[id(s)]
        if lying and not any(
            min(b, lying[2] + lying[3]) - max(a, lying[2] - lying[3]) > 0.5
            for a, b in builder.occupied(s)
        ):
            axis, centre, depth, radius, bore = lying
            a, b, c, d = s.bounds
            start, length = (a, c - a) if axis == "Y" else (b, d - b)
            solid = builder.add(
                s,
                depth - radius,
                depth + radius,
                CONFIRMED,
                "직각 방향 뷰의 원형 윤곽",
                plane="YZ" if axis == "Y" else "XZ",
                profile=[centre, depth, radius],
                span=(start, length),
            )
            if bore:
                solid.bores.append([centre, depth, bore])
            continue
        if not ranges and s.family() in sizes:
            ranges, status = sizes[s.family()][0], ASSUMED
        if len(ranges) > 1 and floor and not builder.occupied(s):
            # The plate hides the middle of a pipe, leaving its two ends in every view.
            joined = [ranges[0]]
            for a, b in ranges[1:]:
                if joined[-1][1] > low - 0.5 and a < floor[-1][1] + 0.5:
                    joined[-1] = (joined[-1][0], b)
                else:
                    joined.append((a, b))
            ranges = joined
        if ranges:
            placed = [builder.place(s, a, b, status) for a, b in ranges]
            if not any(placed):
                skipped.append(s)
            continue
        # Without depth evidence, concentric lines inside an attached part are its bore.
        parents = [q for q in builder.solids[1:] if _covers(q.shape, s) and q.occupied(s)]
        if parents:
            top = max(parents, key=lambda q: q.high)
            if hypot(*(p - q for p, q in zip(top.shape.center, s.center))) < 0.3 * min(top.shape.size):
                builder.carve(s, top.low, top.high)
            else:
                skipped.append(s)
            continue
        along = edges.intersection(s.polygon.exterior).length / s.polygon.exterior.length
        if along > 0.4 and max(s.size) > 0.2 * min(body.size):
            # A contour that follows the body edge divides a surface. It is not a part on it.
            seams.append(s)
            continue
        material = builder.occupied(s)
        if not material or (s.round and s.round[2] < _small(front)):
            skipped.append(s)
            continue
        base = material[-1][1]
        builder.add(s, base, base + thickness, UNKNOWN, "높이 근거 없음 · 바닥 두께로 임시 표시")
    for solid in list(builder.solids[1:]):
        for shape, a, _ in list(solid.cuts):
            if shape.round:
                builder.opening_below(shape, a)

    def hidden(shape, low, high, why, **options):
        return Solid(shape, round(low, 2), round(high, 2), CONFIRMED, why, **options)

    builder.notes += sideview.complete(view, builder.solids, Shape, hidden, _small(front))
    seams = _continue_ribs(builder, seams, _small(front))
    unclear = 0
    for solid in builder.solids[1:]:
        if solid.plane != "XY" or solid.cuts or solid.shape.round or not solid.shape.rectangular:
            continue
        if solid.high - solid.low < 20:
            continue
        across, along = _walls(solid, sides)
        if across and along:
            a, b, c, d = solid.shape.bounds
            hollow = Shape(box(a + across, b + along, c - across, d - along))
            solid.cuts.append((hollow, solid.low, solid.high))
            solid.why = f"안쪽 벽선 · 벽 두께 {across:g} / {along:g} 추정"
        elif across or along:
            unclear += 1
    notes = list(view["notes"]) + builder.notes
    if unclear:
        notes.append(
            f"속이 빈 구조일 수 있는 블록 {unclear}개를 속이 찬 형상으로 표시했습니다. 단면도를 확인하세요."
        )
    if seams:
        notes.append(
            f"본체 표면을 나누는 선으로 생긴 영역 {len(seams)}곳은 부품으로 세지 않았습니다. "
            "여러 판을 용접한 본체인지 원본에서 확인하세요."
        )
    if skipped:
        notes.append(f"깊이를 확정하지 못한 내부 윤곽 {len(skipped)}곳은 형상에 반영하지 않았습니다.")
    if tiny:
        notes.append(f"탭과 작은 천공 윤곽 {len(tiny)}곳은 생략했습니다.")
    _mark(builder.solids, [*tiny, *skipped])
    return builder.solids, notes


def _continue_ribs(builder, seams, small):
    """A strip that continues a rib around a corner belongs to a rib of the same height."""
    ribs = [
        q
        for q in builder.solids[1:]
        if q.plane == "XY" and q.shape.rectangular and 6 * min(q.shape.size) < max(q.shape.size)
    ]
    known = unary_union([q.shape.polygon for q in builder.solids[1:] if q.plane == "XY"])
    rest, strips = [], []
    for s in seams:
        piece = s.polygon.difference(known.buffer(0.02, join_style="mitre"))
        thin = piece.area / max(0.01, piece.length / 2)
        near = [q for q in ribs if q.shape.polygon.distance(piece) < 0.1]
        if any(0.7 < thin / min(q.shape.size) < 1.3 for q in near):
            strips.append((piece, near[0]))
        else:
            rest.append(s)
    # The third side often has no neighbour with a known height, only another strip.
    while True:
        more = [
            (s, rib)
            for s in rest
            for piece, rib in strips
            if s.polygon.distance(piece) < small
            and 0.7 < 2 * s.area / s.polygon.length / min(rib.shape.size) < 1.3
        ]
        if not more:
            break
        strips.append((more[0][0].polygon, more[0][1]))
        rest.remove(more[0][0])
    if strips:
        gap = 0.6 * small
        area = unary_union([p for p, _ in strips]).buffer(gap, join_style="mitre")
        area = area.buffer(-gap, join_style="mitre").difference(known)
        low, high = strips[0][1].low, strips[0][1].high
        for piece in get_parts(area):
            if piece.geom_type == "Polygon" and min(Shape(piece).size) > 0.5 * small:
                builder.add(Shape(piece), low, high, ASSUMED, "맞닿은 리브와 같은 높이로 가정")
    return rest


def _mark(solids, shapes):
    """Give each round contour without a solid of its own to the part it is drawn on."""
    for s in shapes:
        # The rim is the highest point of a tray, so compare the surface at the hole itself.
        surface = [(q.occupied(s)[-1][1], q) for q in solids if s.round and q.occupied(s)]
        if surface:
            top = max(surface, key=lambda v: v[0])[1]
            top.marks.append([round(v, 2) for v in s.round])


def _places(groups, front):
    """2D detections in front view mm, without the extra raster pixel."""
    unit, left, bottom = front["unit"], front["box"][0], front["box"][3]
    return [
        (ref, g, ((a - left) / unit, (bottom - d) / unit, (c - left) / unit, (bottom - b) / unit))
        for g in groups
        for ref, a, b, c, d in g["boxes"]
    ]


def _labels(solids, places, unit):
    """Reuse 2D location IDs. New contours get N families so omissions become visible."""
    used, families, counters = Counter(), {}, Counter()
    result = []
    for s in solids:
        a, b, c, d = s.shape.bounds
        match = None
        for ref, g, (p, q, r, t) in places:
            if max(abs(a - p), abs(b - q), abs(c - r), abs(d - t)) < max(2.5, 2 / unit):
                match = ref, g
                break
        if match:
            ref, g = match
            used[ref] += 1
            key = ref + ("" if used[ref] == 1 else chr(96 + used[ref]))
            label = g["label"] + ("" if used[ref] == 1 else "-" + str(used[ref]))
            result.append((key, label, g["machining"]))
        else:
            size = (s.shape.family(), round(s.high - s.low))
            family = families.setdefault(size, f"N{len(families) + 1}")
            counters[family] += 1
            result.append((f"{family}-{counters[family]:02d}", family, ""))
    return result


def _cuts(solid):
    """Convert depth ranges to the public schema, deepest reachable side first."""
    cuts, lost = [], 0
    for index, (shape, lo, hi) in enumerate(solid.cuts):
        lo, hi = max(lo, solid.low), min(hi, solid.high)
        remaining = [(lo, hi)]
        for region, a, b in solid.cuts[:index]:
            if _covers(region, shape):
                remaining = _subtract(remaining, a, b)
        if not remaining or hi - lo < 0.05:
            continue
        bottom, top = lo - solid.low < 0.05, solid.high - hi < 0.05
        if not (bottom or top):
            # The space above or below was removed by an enclosing recess.
            others = [c for c in solid.cuts if c[0] is not shape and _covers(c[0], shape)]
            ranges = [(solid.low, solid.high)]
            for _, a, b in others:
                ranges = _subtract(ranges, a, b)
            top = not any(min(b, solid.high) - max(a, hi) > 0.05 for a, b in ranges)
            bottom = not top and not any(min(b, lo) - max(a, solid.low) > 0.05 for a, b in ranges)
        if lo - solid.low < 0.05 and solid.high - hi < 0.05:
            cuts.append({"side": "THROUGH", "depth": 0, "profile": shape.profile()})
        elif top:
            through = lo - solid.low < 0.05
            depth = 0 if through else round(solid.high - lo, 2)
            cuts.append(
                {"side": "THROUGH" if through else "MAX", "depth": depth, "profile": shape.profile()}
            )
        elif bottom:
            cuts.append({"side": "MIN", "depth": round(hi - solid.low, 2), "profile": shape.profile()})
        else:
            lost += 1
    return cuts, lost


def _name(solid, index):
    if index == 0:
        return "본체"
    if solid.plane != "XY":
        return "측면 부착판 후보" if isinstance(solid.profile[0], list) else "가로 원통 후보"
    height, width = solid.high - solid.low, min(solid.shape.size)
    if solid.shape.round:
        if not solid.cuts:
            return "원형 부재 후보"
        return "관 후보" if height > 0.5 * width else "링 후보"
    if height >= 20 and solid.why.startswith("안쪽 벽선"):
        return "상자 벽체 후보"
    if height > 0.5 * width:
        return "리브 후보" if max(solid.shape.size) > 12 * width else "블록 후보"
    return "틀 후보" if any(c[0].area > 0.4 * solid.shape.area for c in solid.cuts) else "부착판 후보"


def _rings(area):
    """Outer rings of a view silhouette, light enough to cache."""
    polygons = [p for p in get_parts(area.simplify(0.1)) if p.geom_type == "Polygon"]
    return [[[round(x, 2), round(y, 2)] for x, y in p.exterior.coords] for p in polygons if p.area > 4]


def _enlarge(value, factor):
    if isinstance(value, (list, tuple)):
        return [_enlarge(v, factor) for v in value]
    return round(value * factor, 2)


def profiles(sides, coarse=1):
    """Straight strokes of all registered views in each direction, kept for the depth check."""
    result = []
    for axis in "XY":
        rows = [s for s in sides if s.axis == axis]
        if rows:
            # One section can omit a part that another section or a hidden line shows.
            ends = _enlarge([list(e) for s in rows for e in s.ends], coarse)
            faces = _enlarge([list(f) for s in rows for f in s.faces], coarse)
            views = [
                {
                    "page": s.name,
                    "rect": list(s.sheet[0]),
                    "map": [v / coarse if k % 2 else v for k, v in enumerate(s.sheet[1])],
                    "outline": _enlarge(_rings(s.outline), coarse),
                }
                for s in rows
                if s.sheet
            ]
            result.append({"axis": axis, "ends": ends, "faces": faces, "views": views})
    return result


def reconstruct(pages, config, groups, heights=None):
    """Public entry. `heights` holds user-entered values by family: {label: mm}."""
    view, reason = drawing.read(pages, config)
    if not view:
        return [], {"reason": reason, "notes": []}
    places = _places(groups, view["front"])
    solids, notes = solve(view, [p[2] for p in places])
    if not solids:
        return [], {"reason": notes[0], "notes": notes}
    parts, dropped = [], 0
    coarse = view["front"]["coarse"]
    for index, (s, (key, label, machining)) in enumerate(
        zip(solids, _labels(solids, places, view["front"]["unit"]))
    ):
        height = (heights or {}).get(label) if index and s.plane == "XY" else None
        height = height / coarse if height else None
        status = s.status
        if height:
            # Openings that reached the old front surface continue to the new one.
            top = round(s.low + height, 2)
            s.cuts = [(q, a, top if abs(b - s.high) < 0.1 else b) for q, a, b in s.cuts if a < top]
            s.high, status = top, "entered"
        low, high = s.low, s.high
        why = "사용자 입력 높이" if status == "entered" else s.why
        if s.plane == "XY":
            cuts, lost = _cuts(s)
            dropped += lost
            p = part(
                "BASE" if index == 0 else key,
                _name(s, index),
                "XY",
                low,
                round(high - low, 2),
                s.shape.profile(),
                "",
            )
            p["cuts"] = cuts
        else:
            p = part(
                key,
                _name(s, index),
                s.plane,
                round(s.span[0], 2),
                round(s.span[1], 2),
                s.profile if isinstance(s.profile[0], list) else [s.profile],
                "",
                s.bores,
            )
            p["cuts"] = [{"side": "THROUGH", "depth": 0, "profile": q} for q in s.openings]
        size = " × ".join(f"{round(v * coarse, 1):g}" for v in s.shape.size)
        p["source"] = (
            f"정면 {size} · 높이 {round((high - low) * coarse, 2):g} · {STATUS.get(status, '입력')} · {why}"
        )
        p.update(status=status, group=label, ref=key, machining=machining)
        if s.marks:
            p["marks"] = s.marks
        if coarse > 1:
            for k in ("start", "length", "profile", "holes", "marks"):
                if k in p:
                    p[k] = _enlarge(p[k], coarse)
            for c in p["cuts"]:
                c.update(depth=_enlarge(c["depth"], coarse), profile=_enlarge(c["profile"], coarse))
        parts.append(p)
    if dropped:
        notes.append(f"표현할 수 없는 내부 빈 공간 {dropped}곳을 생략했습니다.")
    limit = 120
    if len(parts) > limit:
        notes.append(f"부품 후보 {len(parts)}개 중 큰 순서로 {limit}개만 표시했습니다.")
        parts = parts[:limit]
    report = {
        "reason": "",
        "notes": notes,
        "views": [f"{s.name}쪽 {'평면 방향' if s.axis == 'X' else '측면 방향'}" for s in view["sides"]],
        "profiles": profiles(view["sides"], coarse),
        "status": dict(Counter(p["status"] for p in parts)),
    }
    return parts, report
