"""Parts that only the side, plan and section views show.

The front contour search cannot see a part behind the body. Such a part still has an outer
face in both edge views. Faces at the same depth give its width and height, the material
between that face and the model gives its length."""

from itertools import pairwise
from math import atan2, hypot, pi

from shapely import get_parts, unary_union
from shapely.geometry import LineString, Point, Polygon, box


def _extent(solid, axis):
    """Range of a solid along the view axis."""
    a, b, c, d = solid.shape.bounds
    return (a, c) if axis == "X" else (b, d)


class Face:
    """An outer surface seen edge-on, with the material behind it."""

    def __init__(self, level, low, high, end, area):
        self.level, self.low, self.high, self.end, self.area = level, low, high, end, area

    @property
    def flat(self):
        return self.area.area > 0.995 * (self.high - self.low) * abs(self.end - self.level)


def _grow(area, level, low, high, end, step=0.25):
    """Chamfers widen the part evenly away from its face. A sudden step is another part."""
    direction = 1 if end > level else -1
    depth = level
    while abs(end - depth) > step:
        depth += direction * step
        line = area.intersection(LineString([(low - 9 * step, depth), (high + 9 * step, depth)]))
        hits = [g.bounds for g in get_parts(line) if g.length > 0.6 * (high - low)]
        if not hits:
            break
        a, c = min(hits[0][0], low), max(hits[0][2], high)
        if low - a > 4 * step or c - high > 4 * step:
            break
        low, high = a, c
    return low, high


def faces(side, solids, least=3):
    """Outer faces whose material is not part of the model yet."""
    outline = side.outline
    rects = [(q, *_extent(q, side.axis), q.low, q.high) for q in solids]
    result = []
    for level, a, b in side.faces:
        if b - a < least:
            continue
        edge = min(0.3, 0.2 * (b - a))
        for sign in (1, -1):
            lo, hi = sorted((level + 0.2 * sign, level + 0.8 * sign))
            inside = box(a + edge, lo, b - edge, hi)
            lo, hi = sorted((level - 0.2 * sign, level - 0.8 * sign))
            outside = box(a + edge, lo, b - edge, hi)
            if (
                outline.intersection(inside).area < 0.9 * inside.area
                or outline.intersection(outside).area > 0.7 * outside.area
            ):
                continue
            known = unary_union([box(p, r, s, t) for _, p, s, r, t in rects])
            if inside.difference(known.buffer(0.6, join_style="mitre")).area < 0.1 * inside.area:
                continue
            # The next part that is wider than this face carries it.
            stops = [
                (r if sign > 0 else t)
                for q, p, s, r, t in rects
                if min(s, b) - max(p, a) > 0.5 * (b - a)
                and (p < a - 1 or s > b + 1 or (q is solids[0] and p < a + 1 and s > b - 1))
            ]
            stops = [v for v in stops if (v - level) * sign > 0.8]
            if not stops:
                continue
            end = min(stops) if sign > 0 else max(stops)
            low, high = _grow(outline, level, a, b, end)
            area = outline.intersection(box(low, min(level, end), high, max(level, end)))
            area = area.buffer(-0.3, join_style="mitre").buffer(0.3, join_style="mitre")
            area = max(get_parts(area), key=lambda p: p.area, default=None)
            if area is None or area.geom_type != "Polygon":
                continue
            found = Face(level, low, high, end, Polygon(area.exterior))
            if not any(
                abs(f.level - level) < 0.5 and abs(f.low - low) < 0.8 and abs(f.high - high) < 0.8
                for f in result
            ):
                result.append(found)
    return result


def _merge(views):
    """Different sections of the same axis repeat the same face."""
    result = []
    for found in views:
        for f in found:
            if not any(
                abs(f.level - g.level) < 0.6
                and abs(f.low - g.low) < 1
                and abs(f.high - g.high) < 1
                and abs(f.end - g.end) < 1
                for g in result
            ):
                result.append(f)
    return result


def arcs(paths, x, y):
    """Radii of circles around a point with the share of each circle that is drawn."""
    found = {}
    for p in paths:
        for (a, b), (c, d) in pairwise(p):
            r, s = hypot(a - x, b - y), hypot(c - x, d - y)
            if abs(r - s) > 0.15 or r < 1.5 or hypot(c - a, d - b) > 1.2 * r:
                continue
            turn = abs((atan2(d - y, c - x) - atan2(b - y, a - x) + pi) % (2 * pi) - pi)
            found.setdefault(round((r + s) * 2.5) / 5, []).append(turn)
    result = {}
    for r in sorted(found):
        near = [k for k in result if abs(k - r) < 0.35]
        if near:
            result[near[0]] += sum(found[r])
        else:
            result[r] = sum(found[r])
    return {r: min(1, v / (2 * pi)) for r, v in result.items()}


def _traced(paths, outline, count=48):
    """Share of an outline that is drawn in the front view."""
    if not paths:
        return 0
    lines = unary_union([LineString(p) for p in paths])
    points = [outline.interpolate(k / count, normalized=True) for k in range(count)]
    return sum(lines.distance(p) < 0.6 for p in points) / count


def _match(wide, tall, front):
    """Pair faces at one depth. The front view decides when several pairs are possible."""
    pairs = []
    for f in wide:
        for g in tall:
            if abs(f.level - g.level) > 0.6 or abs(f.end - g.end) > 1.5:
                continue
            x, y = (f.low + f.high) / 2, (g.low + g.high) / 2
            w, h = f.high - f.low, g.high - g.low
            circle = 0
            if abs(w - h) < 3:
                around = arcs(front, x, y)
                circle = max((v for r, v in around.items() if abs(r - max(w, h) / 2) < 0.8), default=0)
            square = _traced(front, box(f.low, g.low, f.high, g.high).exterior)
            pairs.append((max(circle, square), circle > 0.3 and circle >= square, f, g))
    result = []
    for score, is_round, f, g in sorted(pairs, key=lambda p: -p[0]):
        rivals = sum(q[2] is f or q[3] is g for q in pairs) > 1
        if not rivals or score > 0.35:
            result.append((is_round, f, g))
    return result


def _bores(sides, front, x, y, radius, low, high):
    """Hidden circles of the front view whose edges also run through the part sideways."""
    result = []
    for r, share in arcs(front, x, y).items():
        if share < 0.3 or not 0.2 * radius < r < 0.96 * radius:
            continue
        for s in sides:
            centre = x if s.axis == "X" else y
            ends = [e[0] for e in s.ends if e[1] < low + 1 + s.slack and e[2] > high - 1 - s.slack]
            if all(any(abs(e - v) < 0.5 for e in ends) for v in (centre - r, centre + r)):
                result.append(r)
                break
    return max(result, default=None)


def _openings(sides, axis, area, small):
    """Closed contours inside the profile of a plate seen from its broad side."""
    result = []
    for s in sides:
        if s.axis != axis or result:
            continue
        for f in s.regions:
            hole = Polygon(f.exterior)
            a, b, c, d = hole.bounds
            if (
                min(c - a, d - b) >= small
                and hole.area < 0.5 * area.area
                and (area.buffer(-0.5).contains(hole))
            ):
                result.append(hole)
    return [h for h in result if not any(h is not q and q.contains(h) for q in result)]


def complete(view, solids, make_shape, make_solid, small):
    """Add, lengthen or widen parts so that the model fills the side views."""
    front = view["front"]["paths"] + view["front"].get("hidden", [])
    left, _, _, bottom = view["front"]["box"]
    unit = view["front"]["unit"]
    front = [[((x - left) / unit, (bottom - y) / unit) for x, y in p] for p in front]
    sides = view["sides"]
    added, notes = [], []
    least = min(3, 0.9 * small)
    wide = _merge([faces(s, solids, least) for s in sides if s.axis == "X"])
    tall = _merge([faces(s, solids, least) for s in sides if s.axis == "Y"])
    for is_round, f, g in _match(wide, tall, front):
        low, high = sorted((f.level, (f.end + g.end) / 2))
        bounds = f.low, g.low, f.high, g.high
        x, y = (f.low + f.high) / 2, (g.low + g.high) / 2
        radius = max(f.high - f.low, g.high - g.low) / 2
        outer = Point(x, y).buffer(radius, quad_segs=24) if is_round else box(*bounds)
        if not is_round and abs(f.high - f.low - g.high + g.low) < 1.2:
            # A round part with flats: the circle is wider than the flats and cut by them.
            rings = [r for r, v in arcs(front, x, y).items() if v > 0.3]
            rings = [r for r in rings if radius + 0.7 < r < 1.4 * radius]
            if rings:
                outer = outer.intersection(Point(x, y).buffer(max(rings), quad_segs=24))
        shape = make_shape(outer)
        if f.level < f.end:
            # A recessed back lies deeper than the rim that limits the side view.
            above = [a for q in solids for a, _ in q.occupied(shape) if a > high - 0.6]
            high = max(high, min(above, default=high))
        twin = next(
            (
                q
                for q in solids
                if q.plane == "XY"
                and max(abs(p - r) for p, r in zip(q.shape.center, (x, y))) < 1
                and max(abs(p - r) for p, r in zip(q.shape.size, (f.high - f.low, g.high - g.low)))
                < 3.5
            ),
            None,
        )
        core = next(
            (
                q
                for q in solids[1:]
                if q.plane == "XY"
                and q.shape.round
                and not q.cuts
                and hypot(q.shape.center[0] - x, q.shape.center[1] - y) < 0.6
                and q.shape.size[0] < 2 * radius - 1
                and min(q.high, high) - max(q.low, low) > 0.6 * (high - low)
            ),
            None,
        )
        if twin:
            # The front view showed only the near end of this part.
            through = [
                e
                for s in sides
                for e in s.ends
                if min(abs(e[0] - v) for v in _extent(twin, s.axis)) < 1.5
                and e[1] < min(high, twin.high) - 0.5
                and e[2] > max(low, twin.low) + 0.5
            ]
            touching = low - 0.6 < twin.high and high + 0.6 > twin.low
            if touching or through:
                _clear(solids, twin, twin.shape, min(low, twin.low), max(high, twin.high))
                twin.low, twin.high = round(min(low, twin.low), 2), round(max(high, twin.high), 2)
                twin.cuts = [
                    (q, twin.low, twin.high) if q.round else (q, a, b) for q, a, b in twin.cuts
                ]
                twin.why = "측면도에서 전체 길이 확인"
                continue
        if core:
            bore = core.shape
            core.low, core.high = round(min(low, core.low), 2), round(max(high, core.high), 2)
            _clear(solids, core, shape, core.low, core.high)
            core.shape, core.cuts = shape, [(bore, core.low, core.high)]
            core.why = "측면도에서 외경 확인 · 정면의 안쪽 원은 내경"
            continue
        why = "측면도와 평면도에만 보이는 부재"
        if is_round or (f.flat and g.flat):
            solid = make_solid(shape, low, high, why)
            bore = is_round and _bores(sides, front, x, y, radius, low, high)
            if bore:
                hole = make_shape(Point(x, y).buffer(bore, quad_segs=24))
                solid.cuts.append((hole, solid.low, solid.high))
        else:
            # Extrude the view that shows the more complex outline.
            plan = not f.flat and (
                g.flat or f.area.area / (f.high - f.low) < g.area.area / (g.high - g.low)
            )
            face, span = (f, g) if plan else (g, f)
            solid = make_solid(
                shape,
                low,
                high,
                why,
                plane="XZ" if plan else "YZ",
                profile=[
                    [round(u, 2), round(v, 2)]
                    for u, v in list(face.area.simplify(0.08).exterior.coords)[:-1]
                ],
                span=(span.low, span.high - span.low),
            )
            holes = _openings(sides, "X" if plan else "Y", face.area, small)
            solid.openings = [
                [[round(u, 2), round(v, 2)] for u, v in list(h.simplify(0.05).exterior.coords)[:-1]]
                for h in holes
            ]
            if holes:
                notes.append(f"측면 부재의 개구 {len(holes)}곳은 관통으로 가정했습니다.")
            if not (f.flat or g.flat):
                notes.append("두 방향 모두 경사진 측면 부재 1개는 한 방향의 형상만 반영했습니다.")
        for q in solids[1:]:
            # Rounded corners shift a recorded end slightly. Let both parts meet at one face.
            if q.plane == "XY" and 0 < solid.high - q.low < 0.6 and q.touches(shape, low, high):
                q.cuts = [(c, solid.high if a <= q.low else a, b) for c, a, b in q.cuts]
                q.low = solid.high
        added.append(solid)
        solids.append(solid)
    if added:
        notes.append(f"정면에 보이지 않는 부재 {len(added)}개를 측면도와 평면도에서 찾았습니다.")
    return notes


def _clear(solids, keep, shape, low, high):
    """A part that continues through the plate needs an opening there."""
    for q in solids:
        if q is keep or q.plane != "XY":
            continue
        for a, b in q.occupied(shape):
            lo, hi = max(a, low), min(b, high)
            if hi - lo > 0.2:
                q.cuts.append((shape, lo, hi))
