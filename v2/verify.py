"""Check an interpretation against the drawing. The AI proposes, these measurements decide.

For every view the AI names as a projection (or a section with a direction), the parts are projected
at the view scale and slid to their best place. Two shares are counted:
  explained  – drawn outline length lying on a model edge
  supported  – model edge length lying on a drawn line (solid or hidden)
Then solids are checked for clashes and for parts that touch nothing.
"""

import re

import cv2
import numpy as np

import model3d

PT_PER_MM = 72 / 25.4
PROJECTIONS = set(model3d.VIEWS)


def _spread(a, b, step):
    """Points every `step` along each piece a→b (the start included, the end not): for every piece
    max(1, int(length / step)) points at fractions i / n. Also returns the count per piece."""
    d = b - a
    n = np.maximum(1, (np.hypot(d[:, 0], d[:, 1]) / step).astype(int))
    piece = np.repeat(np.arange(len(n)), n)
    i = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    t = (i * (1.0 / n[piece]))[:, None]  # the values np.linspace(0, 1, n, endpoint=False) gives
    return a[piece] + d[piece] * t, n


def _sample(points, step=1.0):
    p = np.asarray(points, float)
    if len(p) < 2:
        return p[-1:]
    pts, _ = _spread(p[:-1], p[1:], step)
    return np.vstack([pts, p[-1:]])


def _turn(line, turn):
    """Rotate screen coordinates counter-clockwise by 0/90/180/270 degrees."""
    uv = np.asarray(line, float)
    u, v = uv[:, 0], uv[:, 1]
    out = {0: (u, v), 90: (-v, u), 180: (-u, -v), 270: (v, -u)}[turn]
    return np.column_stack(out)


def _segments_in(page, box, margin=3.0):
    """Drawn outline (solid, outline pen, holes included: the code drills small ones from the drawing's
    circles), every line a model edge may lie on, and the outline with break lines (the border of a detail)."""
    seg = page["segments"]
    if not len(seg):
        return seg, seg, seg
    x0, y0, x1, y1 = box
    mx, my = (seg[:, 0] + seg[:, 2]) / 2, (seg[:, 1] + seg[:, 3]) / 2
    inside = (mx >= x0 - margin) & (mx <= x1 + margin) & (my >= y0 - margin) & (my <= y1 + margin)
    pen = page["pen"]
    solid = seg[:, 5] == 0
    thick = seg[:, 4] >= 0.75 * pen - 1e-6 if pen > 0 else np.ones(len(seg), bool)
    medium = seg[:, 4] >= 0.5 * pen - 1e-6 if pen > 0 else np.ones(len(seg), bool)
    free = seg[:, 7] == 1 if seg.shape[1] > 7 else np.zeros(len(seg), bool)
    drawn = seg[inside & solid & thick & ~free]
    every = seg[inside & ((solid & medium) | (seg[:, 5] == 1))]
    return drawn, every, seg[inside & solid & thick]


def _region(border, shape, origin, grow):
    """Mask of the area a detail shows: what its outline and break lines enclose, grown by `grow` pt."""
    canvas = np.zeros(shape, np.uint8)
    for x0, y0, x1, y1, *_ in border:
        a = (int(round(x0 - origin[0])), int(round(y0 - origin[1])))
        b = (int(round(x1 - origin[0])), int(round(y1 - origin[1])))
        cv2.line(canvas, a, b, 255, 2)
    canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    outside = canvas.copy()
    mask = np.zeros((shape[0] + 2, shape[1] + 2), np.uint8)
    cv2.floodFill(outside, mask, (0, 0), 128)
    region = (outside != 128).astype(np.uint8)
    g = max(1, int(round(grow)))
    return cv2.dilate(region, np.ones((2 * g + 1, 2 * g + 1), np.uint8)) > 0


def _points(seg, step=1.0):
    """Every piece sampled as _sample does it: its spread points, then its end point."""
    if not len(seg):
        return np.zeros((0, 2))
    a, b = np.asarray(seg[:, 0:2], float), np.asarray(seg[:, 2:4], float)
    pts, n = _spread(a, b, step)
    out = np.empty((len(pts) + len(seg), 2))
    ends = np.cumsum(n + 1) - 1  # each piece's end goes right after its own points
    keep = np.ones(len(out), bool)
    keep[ends] = False
    out[keep] = pts
    out[ends] = b
    return out


def _distance(points, shape, origin):
    """Distance (pt) from every canvas pixel to the nearest of `points`."""
    canvas = np.full(shape, 255, np.uint8)
    idx = np.round(points - origin).astype(int)
    ok = (idx[:, 0] >= 0) & (idx[:, 0] < shape[1]) & (idx[:, 1] >= 0) & (idx[:, 1] < shape[0])
    canvas[idx[ok, 1], idx[ok, 0]] = 0
    return cv2.distanceTransform(canvas, cv2.DIST_L2, 3)


def _lookup(dist, points, origin):
    idx = np.round(points - origin).astype(int)
    h, w = dist.shape
    ok = (idx[:, 0] >= 0) & (idx[:, 0] < w) & (idx[:, 1] >= 0) & (idx[:, 1] < h)
    out = np.full(len(points), 1e6)
    out[ok] = dist[idx[ok, 1], idx[ok, 0]]
    return out


def _shift_counts(idx, mask, ax, ay):
    """For every integer shift (ax[i], ay[j]): how many of the pixel positions `idx` (x, y), moved by the
    shift, fall on a True pixel of `mask` (positions off the mask count as False). One FFT correlation."""
    out = np.zeros((len(ax), len(ay)), np.int64)
    if not len(idx):
        return out
    h, w = mask.shape
    pad = int(max(np.abs(ax).max(), np.abs(ay).max())) + 1
    x, y = idx[:, 0] + pad, idx[:, 1] + pad
    ok = (x >= 0) & (x < w + 2 * pad) & (y >= 0) & (y < h + 2 * pad)  # others never reach the mask
    hist = np.zeros((h + 2 * pad, w + 2 * pad))
    np.add.at(hist, (y[ok], x[ok]), 1.0)
    target = np.zeros_like(hist)
    target[pad:pad + h, pad:pad + w] = mask
    size = (hist.shape[0] + pad, hist.shape[1] + pad)  # room so the circular correlation never wraps
    corr = np.fft.irfft2(np.conj(np.fft.rfft2(hist, size)) * np.fft.rfft2(target, size), size)
    # corr[b, a] = sum over pixels c of hist[c] * target[c + (a, b)]
    counts = np.rint(corr[np.ix_(np.asarray(ay) % size[0], np.asarray(ax) % size[1])]).astype(np.int64)
    return counts.T


def _near_groups(points, touches):
    """Mask of drawn points whose connected line group has at least one point touching the model."""
    lo = points.min(axis=0) - 4
    size = (points.max(axis=0) - lo + 8).astype(int) + 1
    canvas = np.zeros((size[1], size[0]), np.uint8)
    idx = np.round(points - lo).astype(int)
    canvas[idx[:, 1], idx[:, 0]] = 255
    canvas = cv2.dilate(canvas, np.ones((5, 5), np.uint8))
    n, labels, _, _ = cv2.connectedComponentsWithStats(canvas)
    group = labels[idx[:, 1], idx[:, 0]]
    good = np.zeros(n, bool)
    good[np.unique(group[touches])] = True
    return good[group]

def _clusters(points, gap=12.0):
    """Boxes around groups of points (pt), largest first."""
    if not len(points):
        return []
    lo = points.min(axis=0) - 2
    size = (points.max(axis=0) - lo + 4).astype(int) + 1
    canvas = np.zeros((size[1], size[0]), np.uint8)
    idx = np.round(points - lo).astype(int)
    canvas[idx[:, 1], idx[:, 0]] = 255
    canvas = cv2.dilate(canvas, np.ones((int(gap), int(gap)), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(canvas)
    boxes = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        inside = (idx[:, 0] >= x) & (idx[:, 0] < x + w) & (idx[:, 1] >= y) & (idx[:, 1] < y + h)
        boxes.append((int(inside.sum()), [x + lo[0], y + lo[1], x + w + lo[0], y + h + lo[1]]))
    boxes.sort(key=lambda b: -b[0])
    return boxes


def _in_box(points, box, pad=0.0):
    x0, y0, x1, y1 = box
    return ((points[:, 0] >= x0 - pad) & (points[:, 0] <= x1 + pad)
            & (points[:, 1] >= y0 - pad) & (points[:, 1] <= y1 + pad))


def _where(uvbox, direction, turn):
    """A box in view millimetres (u0, v0, u1, v1) as model axis ranges, e.g. 'X 520~740, Z 0~600'."""
    back = {0: 0, 90: 270, 180: 180, 270: 90}[turn]
    corners = _turn([(uvbox[0], uvbox[1]), (uvbox[2], uvbox[3])], back)
    (ua, us), (va, vs), _ = model3d.VIEWS[direction]
    ranges = {}
    for col, (axis, sign) in enumerate(((ua, us), (va, vs))):
        lo, hi = sorted(corners[:, col] * sign)
        ranges[axis] = f"{'XYZ'[axis]} {round(lo)}~{round(hi)}"
    return ", ".join(ranges[a] for a in sorted(ranges))


def _refine(drawn, model_lines, tol):
    """Sub-point correction (dx, dy) of a placement from matching straight lines: drawn vertical lines
    against model vertical lines give x, horizontal ones give y. CAD lines are exact, so the median
    difference is far finer than the search grid."""
    def axis_lines(segs, axis):
        out = []
        for x0, y0, x1, y1 in segs:
            along, across = (abs(y1 - y0), abs(x1 - x0)) if axis == 0 else (abs(x1 - x0), abs(y1 - y0))
            if along > 3.0 and across < 0.02 * along:
                pos = (x0 + x1) / 2 if axis == 0 else (y0 + y1) / 2
                lo, hi = sorted((y0, y1) if axis == 0 else (x0, x1))
                out.append((pos, lo, hi))
        return np.array(out).reshape(-1, 3)

    model_segs = [(a[0], a[1], b[0], b[1]) for line in model_lines for a, b in zip(line[:-1], line[1:])]
    shift = []
    for axis in (0, 1):
        d, m = axis_lines(drawn[:, :4], axis), axis_lines(model_segs, axis)
        diffs = []
        if len(d) and len(m):
            for pos, lo, hi in d:
                ok = (np.abs(m[:, 0] - pos) <= tol) & (np.minimum(m[:, 2], hi) - np.maximum(m[:, 1], lo) > 0)
                if ok.any():
                    j = np.argmin(np.where(ok, np.abs(m[:, 0] - pos), np.inf))
                    diffs.append(pos - m[j, 0])
        shift.append(float(np.median(diffs)) if len(diffs) >= 2 else 0.0)
    return shift


def _filled(points, shape, origin, close):
    """Area enclosed by the outermost lines through `points`: the silhouette, holes and windows included."""
    canvas = np.zeros(shape, np.uint8)
    idx = np.round(points - origin).astype(int)
    ok = (idx[:, 0] >= 0) & (idx[:, 0] < shape[1]) & (idx[:, 1] >= 0) & (idx[:, 1] < shape[0])
    canvas[idx[ok, 1], idx[ok, 0]] = 255
    canvas = cv2.dilate(canvas, np.ones((3, 3), np.uint8))
    c = max(3, int(round(close)) | 1)
    canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, np.ones((c, c), np.uint8))
    outside = canvas.copy()
    cv2.floodFill(outside, np.zeros((shape[0] + 2, shape[1] + 2), np.uint8), (0, 0), 128)
    return outside != 128


def _silhouette(drawn_pts, model_pts, shape, origin, k, tol):
    """Regions (page pt boxes) where the model's outline goes beyond the drawn outline, and where the drawn
    outline encloses area the model leaves empty. None when the drawn outline does not close."""
    close = max(5.0, 6.0 * k)  # bridge gaps of about 6 mm in the drawn outline
    drawing = _filled(drawn_pts, shape, origin, close)
    model = _filled(model_pts, shape, origin, close)
    if not model.any() or not 0.3 <= drawing.sum() / model.sum() <= 3.0:
        return None
    grow = np.ones((2 * int(tol + 2) + 1,) * 2, np.uint8)
    out = {}
    for name, a, b in (("beyond", model, drawing), ("empty", drawing, model)):
        diff = (a & ~(cv2.dilate(b.astype(np.uint8), grow) > 0)).astype(np.uint8)
        diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(diff)
        least = max((20 * k) ** 2, 0.01 * drawing.sum())  # 20 x 20 mm and 1 % of the view
        boxes = [(int(s[4]), [s[0] + origin[0], s[1] + origin[1], s[0] + s[2] + origin[0], s[1] + s[3] + origin[1]])
                 for s in stats[1:] if s[4] >= least and min(s[2], s[3]) >= 10 * k]
        out[name] = sorted(boxes, key=lambda b: -b[0])[:4]
    return out


def check_view(view, box, page, parts, settings, shapes=None, projections=None):
    """Scores and the best placement of the model in one drawing view.

    A detail shows only a piece of the model, around the model point `center`: only model lines that land
    inside its box count, and the drawn size is not compared.
    """
    direction = view["direction"]
    detail = view["role"] == "detail"
    cut = view["cut_position"] if view["role"] == "section" or (detail and view.get("sectioned")) else None
    k = view["scale"] * PT_PER_MM
    turn = int(view.get("turn", 0)) % 360
    # Views that look the same way at the same cut share one hidden-line removal (`projections` cache).
    key = (direction, None if cut is None else float(cut))
    if projections is None or key not in projections:
        projected = model3d.view_lines(parts, direction, cut, shapes)
        if projections is not None:
            projections[key] = projected
    else:
        projected = projections[key]
    lines = [(pid, _turn(line, turn), vis) for pid, line, vis in projected]
    result = {"id": view["id"], "direction": direction, "role": view["role"], "scale": view["scale"], "turn": turn}
    if not lines:
        return dict(result, explained=0.0, supported=0.0, parts={}, problems=["이 뷰에 투영되는 부품이 없습니다."])
    sampled = [_sample(line, 1.0 / k) for _, line, _ in lines]
    model_uv = np.vstack(sampled)
    owner = np.concatenate([[pid] * len(s) for (pid, _, _), s in zip(lines, sampled)])
    # Hidden edges back a part when the drawing shows them dashed, but drawings often leave them out.
    visible = np.concatenate([[vis] * len(s) for (_, _, vis), s in zip(lines, sampled)]).astype(bool)
    drawn, every, border = _segments_in(page, box)
    drawn_pts, every_pts = _points(drawn), _points(every)
    if not len(drawn_pts):
        return dict(result, explained=0.0, supported=0.0, parts={}, problems=["뷰 안에서 외형선을 찾지 못했습니다."])
    # Lines are exact vectors: hold the model to a few real millimetres, but never below what a pen allows.
    tol = min(settings["tolerance_pt"], max(1.5, settings.get("tolerance_mm", 4.0) * k))
    search = settings["search_pt"]
    bx0, by0, bx1, by1 = box

    def to_page(uv, ox, oy):
        return np.column_stack([ox + uv[:, 0] * k, oy - uv[:, 1] * k])

    if detail:
        c = _turn(model3d._uv([view["center"]], direction), turn)[0]
        ox0, oy0 = (bx0 + bx1) / 2 - c[0] * k, (by0 + by1) / 2 + c[1] * k
        rx = ry = search + 0.25 * max(bx1 - bx0, by1 - by0)
        near = _in_box(to_page(model_uv, ox0, oy0), box, rx + 10)
        if near.sum() < 10:
            return dict(result, explained=0.0, supported=0.0, parts={},
                        problems=["상세도 center 근처에 모델이 없습니다. center(모델 좌표)를 확인하세요."])
        model_uv, owner, visible = model_uv[near], owner[near], visible[near]
    umin, vmin = model_uv.min(axis=0)
    umax, vmax = model_uv.max(axis=0)
    if not detail:
        ox0 = (bx0 + bx1) / 2 - (umin + umax) / 2 * k
        oy0 = (by0 + by1) / 2 + (vmin + vmax) / 2 * k
        rx = max(search, ((bx1 - bx0) - (umax - umin) * k) / 2 + search)
        ry = max(search, ((by1 - by0) - (vmax - vmin) * k) / 2 + search)
    margin = max(rx, ry) + 40
    origin = np.array([min(bx0, ox0 + umin * k) - margin, min(by0, oy0 - vmax * k) - margin])
    far = np.array([max(bx1, ox0 + umax * k) + margin, max(by1, oy0 - vmin * k) + margin])
    shape = (int(far[1] - origin[1]) + 1, int(far[0] - origin[0]) + 1)
    dist_every = _distance(every_pts, shape, origin)
    base = to_page(model_uv, ox0, oy0)
    dist_model = _distance(base, shape, origin)
    # A detail shows what its outline and break lines enclose. Model lines just past a break line are
    # cut off in the drawing; only real outline edges get a margin.
    region = _region(border, shape, origin, 1) if detail else None
    edge = None
    if detail:
        solid_border = border[border[:, 7] == 0] if border.shape[1] > 7 else border
        edge = _distance(_points(solid_border), shape, origin) if len(solid_border) else None

    def shown_in(pts):
        if region is None:
            return np.ones(len(pts), bool)
        idx = np.round(pts - origin).astype(int)
        ok = (idx[:, 0] >= 0) & (idx[:, 0] < shape[1]) & (idx[:, 1] >= 0) & (idx[:, 1] < shape[0])
        out = np.zeros(len(pts), bool)
        out[ok] = region[idx[ok, 1], idx[ok, 0]]
        if edge is not None:
            out |= _lookup(edge, pts, origin) <= tol + 2
        return out

    def search_grid(xs, ys, drawn_set):
        """Best shift on the grid xs × ys (each an evenly spaced run sharing one fraction of a point).

        Counted for every shift at once: how many model points land on a drawn line (and, in a detail,
        inside what it shows), and how many drawn points land on the model. Same counts, same rounding
        and same choice (first best in xs-then-ys order) as trying the shifts one by one."""
        ax, ay = np.round(xs - xs[0]).astype(int), np.round(ys - ys[0]).astype(int)
        model_idx = np.round(base[visible] + np.array([xs[0], ys[0]]) - origin).astype(int)
        drawn_idx = np.round(drawn_set - np.array([xs[0], ys[0]]) - origin).astype(int)
        on_drawn = dist_every <= tol
        if detail:
            shown = region.copy()
            if edge is not None:
                shown |= edge <= tol + 2
            n_model = _shift_counts(model_idx, shown, ax, ay)
            n_hit = _shift_counts(model_idx, shown & on_drawn, ax, ay)
        else:
            n_model = np.full((len(ax), len(ay)), len(model_idx))
            n_hit = _shift_counts(model_idx, on_drawn, ax, ay)
        n_explained = _shift_counts(drawn_idx, dist_model <= tol, -ax, -ay)
        best = None
        for i, dx in enumerate(xs):
            for j, dy in enumerate(ys):
                if n_model[i, j] < 10:
                    continue
                supported = np.float64(n_hit[i, j]) / n_model[i, j]
                explained = np.float64(n_explained[i, j]) / len(drawn_set)
                score = 2 * supported * explained / max(supported + explained, 1e-9)
                if best is None or score > best[0]:
                    best = (score, supported, explained, np.array([dx, dy]))
        return best

    # Coarse: the view box may be larger than the model (a neighbouring detail drawn close by).
    first = search_grid(np.arange(-rx, rx + 0.1, 3.0), np.arange(-ry, ry + 0.1, 3.0), drawn_pts)
    if first is None:
        return dict(result, explained=0.0, supported=0.0, parts={},
                    problems=["상세도 상자 안에 모델이 들어오지 않습니다. center를 확인하세요."])
    coarse = first[3]
    # Drawn line groups that do not reach the placed model belong to another view.
    keep = _near_groups(drawn_pts, _lookup(dist_model, drawn_pts - coarse, origin) <= tol)
    # A hole circle alone on a face touches no model edge but is inside the part: it is this view's.
    inside = _filled(base + coarse, shape, origin, max(5.0, 6.0 * k))
    idx = np.round(drawn_pts - origin).astype(int)
    ok = (idx[:, 0] >= 0) & (idx[:, 0] < shape[1]) & (idx[:, 1] >= 0) & (idx[:, 1] < shape[0])
    keep[ok] |= inside[idx[ok, 1], idx[ok, 0]]
    if keep.any():
        drawn_pts = drawn_pts[keep]
    fine = np.arange(-4.0, 4.1, 1.0)
    _, supported, explained, shift = search_grid(coarse[0] + fine, coarse[1] + fine, drawn_pts) or first
    ox, oy = ox0 + shift[0], oy0 + shift[1]
    # The found place is on a 1 pt grid; lines give the rest (holes are mapped through it).
    fx, fy = _refine(drawn, [to_page(np.asarray(line, float), ox, oy) for _, line, vis in lines if vis], tol)
    ox, oy = ox + fx, oy + fy
    missing = drawn_pts[_lookup(dist_model, drawn_pts - shift, origin) > tol]
    shown = shown_in(base + shift)
    on_line = _lookup(dist_every, base + shift, origin) <= tol
    extra = base[shown & visible & ~on_line] + shift
    part_scores = {}
    for pid in dict.fromkeys(owner[shown]):
        seen = shown & (owner == pid) & visible
        dashed = shown & (owner == pid) & ~visible & on_line
        n = int(seen.sum() + dashed.sum())
        if n:
            part_scores[str(pid)] = [n, round(float((on_line[seen].sum() + dashed.sum()) / n), 3)]

    def mm_box(b):
        (u0, v1), (u1, v0) = [((x - ox) / k, (oy - y) / k) for x, y in ((b[0], b[1]), (b[2], b[3]))]
        return [round(u0), round(v0), round(u1), round(v1)]

    def where(b):
        return _where(b, direction, turn)

    problems = []
    outline = None if detail else _silhouette(drawn_pts, base + shift, shape, origin, k, tol)
    for n, b in (outline or {}).get("beyond", []):
        m = mm_box(b)
        problems.append(f"외곽 불일치: 모델이 도면 외곽 밖으로 나옴 약 {m[2] - m[0]}×{m[3] - m[1]} mm · {where(m)} "
                        "(이 자리에는 실제로 부품이 없음. 이 영역을 차지한 부품의 크기·위치를 줄이거나 나누세요)")
    for n, b in (outline or {}).get("empty", []):
        m = mm_box(b)
        problems.append(f"외곽 불일치: 도면 외곽 안인데 모델이 비어 있음 약 {m[2] - m[0]}×{m[3] - m[1]} mm · {where(m)} "
                        "(빠진 부품이나 판일 수 있음)")
    miss_groups, extra_groups = _clusters(missing), _clusters(extra)
    gap = max(settings["gate"]["largest_gap_mm"], settings["gate"]["largest_gap_share"] * len(drawn_pts) / k)
    largest = max([n for n, _ in miss_groups + extra_groups] or [0]) / k
    (dx0, dy0), (dx1, dy1) = drawn_pts.min(axis=0), drawn_pts.max(axis=0)
    drawn_size = np.array([(dx1 - dx0) / k, (dy1 - dy0) / k])
    model_size = np.array([umax - umin, vmax - vmin])
    for name, d, m in zip(("가로", "세로"), drawn_size, model_size):
        if not detail and abs(d - m) > max(3.0, 0.04 * d):
            problems.append(f"{name} 크기: 도면 약 {d:.0f} mm, 모델 {m:.0f} mm")
    miss = [(n, mm_box(b)) for n, b in miss_groups if n >= 15][:6]
    more = [(n, mm_box(b)) for n, b in extra_groups if n >= 15][:6]
    for n, b in miss:
        problems.append(f"모델에 없는 도면 선 {n / k:.0f} mm 길이 · {where(b)}")
    for n, b in more:
        problems.append(f"도면에 없는 모델 선 {n / k:.0f} mm 길이 · {where(b)}")
    # Small unexplained spots: one is noise, many (often the same size, repeated) are small parts left out.
    spot_mm = max(settings["gate"].get("spot_mm", 5.0), 4.0 / k)
    spots = [mm_box(b) for n, b in miss_groups if n / k >= spot_mm]
    small = [mm_box(b) for n, b in miss_groups if n / k >= spot_mm and n < 15]  # bigger ones are listed above
    same = {}
    for b in small:
        same.setdefault((round((b[2] - b[0]) / 3) * 3, round((b[3] - b[1]) / 3) * 3), []).append(b)
    for (w, h), group in sorted(same.items(), key=lambda g: -len(g[1]))[:4]:
        places = "; ".join(where(b) for b in group[:4])
        problems.append(f"모델에 없는 작은 도면 형상 약 {w}×{h} mm {len(group)}곳 · {places}"
                        + (" 등" if len(group) > 4 else "") + " (빠진 작은 부품이나 단차일 수 있음)")
    return dict(
        result,
        explained=round(float(explained), 3),
        supported=round(float(supported), 3),
        placement=[float(ox), float(oy), float(k)],
        drawn_size=[round(float(v), 1) for v in drawn_size],
        model_size=[round(float(v), 1) for v in model_size],
        missing=[b for n, b in miss_groups if n >= 15][:12],
        extra=[b for n, b in extra_groups if n >= 15][:12],
        beyond=[b for _, b in (outline or {}).get("beyond", [])],
        empty=[b for _, b in (outline or {}).get("empty", [])],
        largest_gap=round(float(largest), 1),
        gap_limit=round(float(gap), 1),
        lines=lines,
        box=list(box) if detail else None,
        spots=len(spots),
        spot_limit=settings["gate"].get("missing_spots", 3),
        parts=part_scores,
        problems=problems,
    )


def structure(answer, description):
    """Problems in the answer itself, before any geometry."""
    issues = []
    known = {v["id"] for v in description["views"]}
    texts = {t["id"] for t in description["texts"]}
    ids = [p["id"] for p in answer["parts"]]
    if not answer["parts"]:
        issues.append("부품이 하나도 없습니다.")
    if len(set(ids)) != len(ids):
        issues.append("부품 id가 중복됩니다.")
    for v in answer["views"]:
        if v["id"] not in known:
            issues.append(f"없는 뷰 id: {v['id']}")
        if v["role"] in PROJECTIONS | {"section"} and v["scale"] <= 0:
            issues.append(f"{v['id']} 축척이 0 이하입니다.")
        if v["role"] == "section" and v["direction"] not in PROJECTIONS:
            issues.append(f"{v['id']} 단면의 보는 방향(direction)이 없습니다.")
        if v["role"] == "detail" and (v["direction"] not in PROJECTIONS or len(v.get("center") or []) != 3):
            issues.append(f"{v['id']} 상세도에 direction(그려진 방향)과 center(상세도 중심의 모델 좌표 3개)가 필요합니다.")
    for p in answer["parts"]:
        if len(p["size"]) != 3 or len(p["position"]) != 3 or min(p["size"]) <= 0:
            issues.append(f"{p['id']} size/position은 3개 값, size는 0보다 커야 합니다.")
        if p["shape"] == "cylinder":
            k = model3d.AXES[p["axis"]]
            other = [p["size"][i] for i in range(3) if i != k]
            if len(other) == 2 and abs(other[0] - other[1]) > 0.5:
                issues.append(f"{p['id']} 원통의 축에 수직인 두 크기가 다릅니다 ({other[0]}, {other[1]}).")
            if p["inner_diameter"] >= min(other or [0]):
                issues.append(f"{p['id']} 내경이 외경보다 크거나 같습니다.")
        if p["shape"] == "prism":
            pts = p.get("profile") or []
            if len(pts) < 3 or any(len(q) != 2 for q in pts):
                issues.append(f"{p['id']} prism의 profile은 [a,b] 꼭짓점 3개 이상이어야 합니다.")
            elif model3d.profile_area(pts) < 1:
                issues.append(f"{p['id']} prism의 profile 넓이가 0입니다(꼭짓점이 한 줄에 있음).")
    return issues


def evidence(answer, description):
    """Evidence entries naming no known text or view id. A warning only: it does not decide the verdict."""
    known = {v["id"] for v in description["views"]} | {t["id"] for t in description["texts"]}
    out = []
    for p in answer["parts"]:
        bad = [e for e in p["evidence"] if not known & set(re.findall(r"[A-Za-z0-9]+", e))]
        if bad:
            out.append(f"{p['id']} 근거에 도면 목록의 id가 없습니다: {', '.join(bad[:4])} (T12, V3처럼 id만 적으세요)")
    return out


def unused_details(answer, description):
    """Detail views that no part cites, directly or through one of their texts: a part may be missing."""
    text_view = {t["id"]: t["view"] for t in description["texts"]}
    cited = set()
    for p in answer["parts"]:
        for e in p["evidence"]:
            for tok in re.findall(r"[A-Za-z0-9]+", e):
                cited.add(tok)
                if text_view.get(tok):
                    cited.add(text_view[tok])
    return [v["id"] for v in answer["views"] if v["role"] == "detail" and v["id"] not in cited]


def part_check(report, parts, gate):
    """Each part must match the drawing in the view that shows it best; a part no view shows fails."""
    best = {}
    for r in report["views"]:
        for pid, (n, s) in r.get("parts", {}).items():
            if n >= 8 and s > best.get(pid, (-1.0, ""))[0]:
                best[pid] = (s, r["id"])
    out = {}
    for p in parts:
        s, vid = best.get(p["id"], (None, None))
        out[p["id"]] = {"supported": s, "view": vid,
                        "ok": s is not None and s >= gate.get("part_supported", 0.75)}
    return out


def run(answer, description, pages, settings):
    """Every check. `pages` are the extracted pages of this drawing in order."""
    gate = settings["gate"]
    report = {"structure": structure(answer, description), "warnings": evidence(answer, description),
              "views": [], "clashes": [], "groups": []}
    parts = [model3d.normalize(p) for p in answer["parts"]]
    if report["structure"] and not parts:
        report["passed"] = False
        return report, []
    shapes = []
    for p in parts:
        try:
            shapes.append(model3d.solid(p))
        except Exception as exc:  # noqa: BLE001 - any OCC failure is a problem of that part
            report["structure"].append(f"{p['id']} 형상을 만들 수 없습니다: {exc}")
            shapes.append(None)
    good = [(p, s) for p, s in zip(parts, shapes) if s is not None]
    boxes = {v["id"]: v for v in description["views"]}
    projections = {}
    for v in answer["views"]:
        direction_ok = v["role"] in PROJECTIONS or (v["role"] in ("section", "detail") and v["direction"] in PROJECTIONS)
        if v["role"] == "detail" and len(v.get("center") or []) != 3:
            direction_ok = False
        if not direction_ok or v["id"] not in boxes:
            continue
        view = dict(v, direction=v["role"] if v["role"] in PROJECTIONS else v["direction"])
        info = boxes[v["id"]]
        report["views"].append(check_view(view, info["box"], pages[info["page"] - 1], [p for p, _ in good], settings,
                                          [s for _, s in good], projections))
    report["clashes"] = model3d.clashes([p for p, _ in good], [s for _, s in good], gate["clash_mm3"])
    report["groups"] = model3d.loose([p for p, _ in good], gate["touch_mm"])
    report["parts"] = part_check(report, [p for p, _ in good], gate)
    report["unused_details"] = unused_details(answer, description)
    failing = [r for r in report["views"] if view_fails(r, gate)]
    report["passed"] = (
        not report["structure"]
        and all(v["ok"] for v in report["parts"].values())
        and not report["unused_details"]
        and len(report["views"]) >= gate["min_views"]
        and not failing
        and not report["clashes"]
        and len(report["groups"]) <= 1
    )
    report["reasons"] = reasons(report, gate)
    return report, shapes


def view_fails(r, gate):
    return (r["explained"] < gate["explained"] or r["supported"] < gate["supported"]
            or r.get("largest_gap", 0) > r.get("gap_limit", 1e9)
            or r.get("spots", 0) > r.get("spot_limit", 1e9))


def reasons(report, gate):
    out = list(report["structure"])
    if len(report["views"]) < gate["min_views"]:
        out.append(f"검증한 뷰가 {len(report['views'])}개뿐입니다 (최소 {gate['min_views']}개).")
    for r in report["views"]:
        if view_fails(r, gate):
            gap = f", 한 곳 불일치 {r['largest_gap']:.0f} mm" if r.get("largest_gap", 0) > r.get("gap_limit", 1e9) else ""
            if r.get("spots", 0) > r.get("spot_limit", 1e9):
                gap += f", 모델에 없는 작은 형상 {r['spots']}곳"
            out.append(
                f"{r['id']}({r['direction']}{' 단면' if r['role'] == 'section' else ''}): "
                f"도면선 설명 {r['explained']:.0%}, 모델선 일치 {r['supported']:.0%}{gap}"
            )
    for pid, v in report.get("parts", {}).items():
        if not v["ok"]:
            out.append(f"부품 {pid}: " + (f"가장 잘 맞는 뷰 {v['view']}에서도 {v['supported']:.0%}만 도면선과 일치"
                                         if v["supported"] is not None else "어느 뷰에서도 확인되지 않음"))
    if report.get("unused_details"):
        out.append("근거로 쓰이지 않은 상세도: " + ", ".join(report["unused_details"]))
    for a, b, v in report["clashes"]:
        out.append(f"형상 겹침 {a} ↔ {b} ({v} mm³)")
    if len(report["groups"]) > 1:
        out.append("떨어져 있는 부품: " + ", ".join("+".join(g) for g in report["groups"][1:]))
    return out


def feedback(report):
    """Text for the next AI round: what failed and where, in view millimetres."""
    rows = ["이전 답을 코드로 검증한 결과입니다. 아래 문제를 고친 전체 답을 다시 내세요.",
            "위치는 모델 좌표(mm)입니다. 뷰에 보이는 두 축만 적었습니다(정면도는 X·Z, 평면도는 X·Y, 측면도는 Y·Z)."]
    outline = [(r, p) for r in report["views"] for p in r["problems"] if p.startswith("외곽 불일치")]
    if outline:
        rows.append("가장 먼저 고칠 것 - 전체 형상(외곽)이 도면과 다릅니다. 창문·구멍보다 이것부터 고치세요:")
        rows += [f"- {r['id']} ({r['direction']}): {p}" for r, p in outline]
    rows += [f"- {r}" for r in report["structure"]]
    rows += [f"- (경고) {r}" for r in report.get("warnings", [])]
    for r in report["views"]:
        kind = {"section": " 단면", "detail": " 상세도"}.get(r["role"], "")
        rows.append(f"- {r['id']} ({r['direction']}{kind}, 축척 {r['scale']}): "
                    f"도면선 설명 {r['explained']:.0%}, 모델선 일치 {r['supported']:.0%}")
        rows += [f"    · {p}" for p in r["problems"] if not p.startswith("외곽 불일치")]
    for pid, v in report.get("parts", {}).items():
        if v["ok"]:
            continue
        if v["supported"] is None:
            rows.append(f"- 부품 {pid}: 어느 검증 뷰에서도 보이지 않습니다. 이 부품이 그려진 상세도나 단면을 "
                        "role, direction, center와 함께 적거나, 위치/크기를 다시 확인하세요.")
        else:
            rows.append(f"- 부품 {pid}: 가장 잘 맞는 뷰 {v['view']}에서도 모델선의 {v['supported']:.0%}만 도면선 위에 있습니다. "
                        "상세도 치수로 크기와 위치를 다시 확인하세요(작은 부품일수록 상세도가 기준).")
    for vid in report.get("unused_details", []):
        rows.append(f"- 상세도 {vid}가 어떤 부품의 evidence에도 없습니다. 그 상세도의 부품이 빠졌는지 확인하고, "
                    "그 부품 evidence에 상세도 id를 넣으세요. 부품이 없는 그림(용접 표시 등)이면 role을 ignore로.")
    for a, b, v in report["clashes"]:
        rows.append(f"- 형상 겹침: {a} 와 {b} 가 {v} mm³ 겹칩니다. 용접 전 부품은 서로 파고들 수 없습니다.")
    if len(report["groups"]) > 1:
        rows.append("- 다른 부품과 닿지 않는 부품 묶음: " + "; ".join(", ".join(g) for g in report["groups"][1:]))
    return "\n".join(rows)


def overlay(page_png, zoom, result, box):
    """Drawing crop with model edges in red, unexplained drawing in magenta boxes, model lines the drawing
    lacks in cyan boxes, and model area outside the drawn outline shaded blue (drawn area the model
    leaves empty: green boxes)."""
    ox, oy, k = result["placement"]
    img = page_png.copy()
    for _, line, *vis in result["lines"]:
        uv = np.asarray(line, float)
        pts = np.column_stack([ox + uv[:, 0] * k, oy - uv[:, 1] * k]) * zoom
        color, width = ((0, 0, 230), 2) if not vis or vis[0] else ((0, 150, 255), 1)  # hidden: thin orange
        cv2.polylines(img, [pts.astype(np.int32)], False, color, width, cv2.LINE_AA)
    if result.get("box"):  # a detail: show the model only inside its box
        x0, y0, x1, y1 = (int(v * zoom) for v in result["box"])
        mask = np.zeros(img.shape[:2], bool)
        mask[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = True
        img[~mask] = page_png[~mask]
    shade = img.copy()
    for b in result.get("beyond", []):
        cv2.rectangle(shade, (int(b[0] * zoom), int(b[1] * zoom)), (int(b[2] * zoom), int(b[3] * zoom)), (255, 120, 0), -1)
    img = cv2.addWeighted(shade, 0.35, img, 0.65, 0)
    for key, color in (("missing", (200, 0, 200)), ("extra", (230, 200, 0)), ("empty", (0, 170, 0))):
        for b in result.get(key, []):
            cv2.rectangle(img, (int(b[0] * zoom) - 4, int(b[1] * zoom) - 4),
                          (int(b[2] * zoom) + 4, int(b[3] * zoom) + 4), color, 2)
    x0, y0, x1, y1 = box
    m = 40
    crop = img[max(0, int((y0 - m) * zoom)):int((y1 + m) * zoom), max(0, int((x0 - m) * zoom)):int((x1 + m) * zoom)]
    return crop
