"""Small holes (taps, bolt and pin holes) come from the drawing's circles, not from the AI.

A circle in a vector PDF is exact. Once the AI has said what each view is and the verifier has placed
the model in it, a full solid circle that no model edge explains is mapped to model coordinates and
drilled into the first part a ray along the view direction meets, through that part. Circles at or
above `small_hole_mm` stay with the AI: such a circle may be a boss or a pipe, not a hole.
"""

import copy
import re
from collections import Counter

import numpy as np
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector

import model3d
import verify

FAR = 1e5


def _hits(shape, start, direction):
    it = IntCurvesFace_ShapeIntersector()
    it.Load(shape, 1e-6)
    it.Perform(gp_Lin(gp_Pnt(*start), gp_Dir(*direction)), 0.0, 2 * FAR)
    return sorted(it.WParameter(i) for i in range(1, it.NbPnt() + 1))


def _to_model(x, y, placement, direction, turn):
    """Page point -> (two model coordinates on the view's screen axes) as {axis: value}."""
    ox, oy, k = placement
    uv = verify._turn([((x - ox) / k, (oy - y) / k)], {0: 0, 90: 270, 180: 180, 270: 90}[turn])[0]
    (ua, us), (va, vs), _ = model3d.VIEWS[direction]
    return {ua: uv[0] * us, va: uv[1] * vs}


def _tap(circle, near):
    """'M5' when a thin partial arc a little larger than the circle shares its centre (a cosmetic thread)."""
    cx, cy, r = circle[:3]
    for c in near:
        if c[5] < 340 and r * 1.05 < c[2] < r * 1.45 and np.hypot(c[0] - cx, c[1] - cy) < 0.15 * r + 0.05:
            return c[2]
    return None


def drawn_holes(view, report_view, page, k_pen, small_mm):
    """Full solid circles in a placed view, smaller than `small_mm`, as model-space hole candidates."""
    circles = page.get("circles")
    if circles is None or not len(circles) or "placement" not in report_view:
        return []
    x0, y0, x1, y1 = view["box"]
    k = report_view["placement"][2]
    inside = (circles[:, 0] >= x0) & (circles[:, 0] <= x1) & (circles[:, 1] >= y0) & (circles[:, 1] <= y1)
    near = circles[inside]
    solid = near[(near[:, 5] >= 300) & (near[:, 4] == 0) & (near[:, 3] >= 0.75 * k_pen)]
    out = []
    for c in solid:
        d = 2 * c[2] / k
        if not 0.8 <= d < small_mm:
            continue
        major = _tap(c, near)
        where = _to_model(c[0], c[1], report_view["placement"], report_view["direction"], report_view["turn"])
        out.append({"at": where, "diameter": round(d, 1), "tap": f"M{round(2 * major / k)}" if major else "",
                    "scale": k, "view": report_view["id"]})
    return out


TAP_NOTE = re.compile(r"(?:(\d+)\s*[xX×]\s*)?(?:(\d+)\s*-\s*)?M(\d+(?:\.\d+)?)(?:\s*[xX×]\s*[\d.]+)?\s*TAP"
                      r"(?:\s*(THRU|DP\s*([\d.]+)))?", re.I)
SIZE_NOTE = re.compile(r"^\s*(?:(\d+)\s*-\s*)?\D?\s*(\d+(?:\.\d+)?)\s*(THRU|DP\s*([\d.]+))\s*$", re.I)


def notes(description):
    """Hole notes of the drawing: [{kind: 'tap'|'size', size, count, depth (0 = through, None = unsaid), view}]."""
    out = []
    for t in description["texts"]:
        text = t["text"]
        for m in TAP_NOTE.finditer(text):
            times, count, size, how, dp = m.groups()
            out.append({"kind": "tap", "size": float(size), "count": int(times or 1) * int(count or 1),
                        "depth": None if how is None else (0.0 if how.upper() == "THRU" else float(dp)),
                        "view": t["view"]})
        m = SIZE_NOTE.match(text)
        if m and not TAP_NOTE.search(text):
            count, size, how, dp = m.groups()
            out.append({"kind": "size", "size": float(size), "count": int(count or 1),
                        "depth": 0.0 if how.upper() == "THRU" else float(dp), "view": t["view"]})
    return out


def _depth(cand, hole_notes):
    """Depth the notes give this hole (0 = through), or None. A note in the same view wins."""
    if cand["tap"]:
        size = float(cand["tap"][1:])
        match = [n for n in hole_notes if n["kind"] == "tap" and abs(n["size"] - size) < 0.01 and n["depth"] is not None]
    else:
        match = [n for n in hole_notes if n["kind"] == "size" and abs(n["size"] - cand["diameter"]) <= 0.5]
    same = [n for n in match if n["view"] == cand["view"]]
    depths = Counter(n["depth"] for n in (same or match))
    if not depths:
        return None
    top = max(depths.values())
    return max(d for d, c in depths.items() if c == top)


def _explained(cand, part, depth_axis, tol):
    """The part the circle lies on already has this hole, or is itself round about this axis there."""
    for h in part.get("holes", []):
        if model3d.AXES[h["axis"]] != depth_axis:
            continue
        if all(abs(h["center"][a] - v) <= tol for a, v in cand["at"].items()) and \
                abs(h["diameter"] - cand["diameter"]) <= max(1.0, 0.25 * cand["diameter"]):
            return True
    if part["shape"] == "cylinder" and model3d.AXES[part["axis"]] == depth_axis:
        lo, hi = model3d.box_of(part)
        c = (lo + hi) / 2
        if all(abs(c[a] - v) <= tol for a, v in cand["at"].items()):
            return True
    return False


def _aligned(report, boxes, slack=2.0, off=1.0):
    """{view id: placement}, where views drawn in line on the sheet agree on their common direction.

    Two views of one product with the same two ends on paper show the same model axis from the same start.
    A view the model fits badly, such as a stepped section, can be placed some way off along it; it then
    takes the position of the best fitting view in line with it."""
    placed = [r for r in report["views"] if r["id"] in boxes and "placement" in r and not r.get("box")]
    out = {r["id"]: list(r["placement"]) for r in report["views"] if "placement" in r}
    for r in placed:
        for side in (0, 1):  # across the sheet, then down it
            def line(q):
                info = boxes[q["id"]]
                return info["page"], q["turn"], model3d.VIEWS[q["direction"]][side], q["placement"][2]
            ends = [boxes[r["id"]]["box"][i] for i in (side, side + 2)]
            group = [q for q in placed if line(q) == line(r) and
                     all(abs(boxes[q["id"]]["box"][i] - e) <= slack for i, e in zip((side, side + 2), ends))]
            best = max(group, key=lambda q: q["explained"] + q["supported"])
            if abs(best["placement"][side] - r["placement"][side]) > off:  # page pt; less is ordinary play
                out[r["id"]][side] = best["placement"][side]
    return out


def add(answer, description, pages, report, settings):
    """The answer with code-found small holes added to its parts, and how many were added."""
    small = settings.get("small_hole_mm", 16)
    parts = [model3d.normalize(p) for p in answer["parts"]]
    shapes = []
    for p in parts:
        try:  # without holes: a ray through a hole already cut would reach the part behind it
            shapes.append(model3d.solid(dict(p, holes=[])))
        except Exception:  # noqa: BLE001 - a part that cannot be built takes no holes
            shapes.append(None)
    boxes = {v["id"]: v for v in description["views"]}
    found = []
    placements = _aligned(report, boxes)
    for r in report["views"]:
        info = boxes.get(r["id"])
        if not info or "placement" not in r:
            continue
        page = pages[info["page"] - 1]
        r = dict(r, placement=placements[r["id"]])
        for cand in drawn_holes(info, r, page, page["pen"], small):
            cand["direction"], cand["role"] = r["direction"], r["role"]
            v = next((v for v in answer["views"] if v["id"] == r["id"]), {})
            sectioned = v.get("role") == "section" or (v.get("role") == "detail" and v.get("sectioned"))
            cand["cut"] = v.get("cut_position") if sectioned else None
            found.append(cand)
    # Main views first: their placement rests on many lines, so they give the position. A detail seen
    # later only sharpens the diameter of a hole already found, or adds one no main view shows.
    found.sort(key=lambda c: (c["role"] == "detail", -c["scale"]))
    hole_notes = notes(description)
    out = copy.deepcopy(answer)
    added, skipped = [], []
    for cand in found:
        (da, ds) = model3d.VIEWS[cand["direction"]][2]
        # A placement is good to about a point on paper: that many millimetres at that scale.
        tol = max(3.0, 1.5 / cand["scale"])
        start = [0.0, 0.0, 0.0]
        for a, v in cand["at"].items():
            start[a] = v
        start[da] = -ds * FAR
        direction = [0.0, 0.0, 0.0]
        direction[da] = float(ds)
        cut = cand["cut"]

        def first_part(origin):
            best = None
            for j, s in enumerate(shapes):
                if s is None:
                    continue
                ts = [t for t in _hits(s, origin, direction) if cut is None or (origin[da] + ds * t - cut) * ds >= -0.01]
                if len(ts) >= 2 and (best is None or ts[0] < best[1][0]):
                    best = (j, ts)
            return best

        best = first_part(start)
        if best is None:
            continue
        i, ts = best
        # Already there, on this part (a hole at the same place on another part is another hole).
        if _explained(cand, out["parts"][i], da, tol):
            continue
        same = _same_hole(cand, [(pid, h) for pid, h in added if pid == out["parts"][i]["id"]], da, tol)
        if same is not None:
            if cand["role"] == "detail":
                same["diameter"] = cand["diameter"]
            continue
        # The whole hole must lie in that part's material: a circle that breaks its edge is on another part
        # (or the model is off here), and drilling it would cut the wrong piece.
        r = cand["diameter"] / 2
        rim = []
        for a in cand["at"]:
            for sign in (-1, 1):
                q = list(start)
                q[a] += sign * r * 0.9
                rim.append(first_part(q))
        if any(h is None or h[0] != i or abs(h[1][0] - ts[0]) > 0.5 for h in rim):
            skipped.append(cand)
            continue
        entry, exit_ = start[da] + ds * ts[0], start[da] + ds * ts[1]
        depth = _depth(cand, hole_notes)
        if depth:  # blind, from the face the view sees
            exit_ = entry + ds * min(depth, abs(exit_ - entry))
        a, b = sorted((entry, exit_))
        center = list(start)
        center[da] = a
        hole = {"center": [round(v, 2) for v in center], "axis": "XYZ"[da], "diameter": cand["diameter"],
                "depth": round(b - a, 2), "tap": cand["tap"], "source": f"도면 원 {cand['view']}"}
        added.append((out["parts"][i]["id"], hole))
    by_part = {}
    for pid, hole in added:
        by_part.setdefault(pid, []).append(hole)
    for p in out["parts"]:
        p["holes"] = list(p.get("holes", [])) + by_part.get(p["id"], [])
    warnings = _count_warnings(added, hole_notes)
    if skipped:
        warnings.append(f"도면 원 {len(skipped)}개는 모델의 한 부품 면 안에 들어가지 않아 구멍으로 넣지 않음 "
                        "(부품 위치·크기가 도면과 다르거나 다른 부품의 구멍)")
    return out, len(added), warnings


def _count_warnings(added, hole_notes):
    """Where the number of holes found differs from what the notes say (a note may also be repeated
    in two views, so this is a warning for a person, not a failure)."""
    out = []
    taps = Counter(h["tap"] for _, h in added if h["tap"])
    said = Counter()
    for n in hole_notes:
        if n["kind"] == "tap":
            said[f"M{n['size']:g}"] += n["count"]
    for size in sorted(set(taps) | set(said)):
        if taps[size] != said[size]:
            out.append(f"{size} 탭: 도면 주석 합계 {said[size]}개, 도면에서 찾은 원 {taps[size]}개")
    return out


def _same_hole(cand, added, depth_axis, tol):
    """A hole found earlier (in another view) at this place, of about this size."""
    for _, h in added:
        if model3d.AXES[h["axis"]] == depth_axis and \
                all(abs(h["center"][a] - v) <= tol for a, v in cand["at"].items()) and \
                abs(h["diameter"] - cand["diameter"]) <= max(1.0, 0.25 * cand["diameter"]):
            return h
    return None
