"""Small holes (taps, bolt and pin holes) come from the drawing's circles, not from the AI.

A circle in a vector PDF is exact. Once the AI has said what each view is and the verifier has placed
the model in it, a full solid circle that no model edge explains is mapped to model coordinates and
drilled into the first part a ray along the view direction meets, through that part. Circles at or
above `small_hole_mm` stay with the AI: such a circle may be a boss or a pipe, not a hole.

A smaller circle inside a hole that goes through its part is seen through that hole: it belongs to the
part behind (a tap behind a bolt hole). A dashed circle is a hole in a face the view does not see; it is
drilled from the far side, but only where no view of the drawing shows that side.
"""

import copy
import re
from collections import Counter

import numpy as np
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector

import holenotes
import model3d
import verify

FAR = 1e5
REACH = 30.0  # mm: how far off a detail may be placed
TOUCH = 1.0  # mm: a part this close behind a through hole is the one its bolt goes into
OPPOSITE = {"front": "back", "back": "front", "top": "bottom", "bottom": "top", "left": "right", "right": "left"}


class _Body:
    """A part's solid, ready for many rays."""

    def __init__(self, part):
        self.lo, self.hi = model3d.box_of(part)
        self.rays = IntCurvesFace_ShapeIntersector()
        self.shape = model3d.solid(dict(part, holes=[]))  # without holes: a ray through one would reach the part behind
        self.rays.Load(self.shape, 1e-6)

    def spans(self, start, axis, sign):
        """[(in, out)]: where a ray along `axis` runs inside the solid."""
        if any(not self.lo[a] - 0.01 <= start[a] <= self.hi[a] + 0.01 for a in range(3) if a != axis):
            return []
        direction = [0.0, 0.0, 0.0]
        direction[axis] = float(sign)
        self.rays.Perform(gp_Lin(gp_Pnt(*start), gp_Dir(*direction)), 0.0, 2 * FAR)
        ts = sorted(self.rays.WParameter(i) for i in range(1, self.rays.NbPnt() + 1))
        return list(zip(ts[::2], ts[1::2]))


def _to_model(x, y, placement, direction, turn):
    """Page point -> (two model coordinates on the view's screen axes) as {axis: value}."""
    ox, oy, k = placement
    uv = verify._turn([((x - ox) / k, (oy - y) / k)], {0: 0, 90: 270, 180: 180, 270: 90}[turn])[0]
    (ua, us), (va, vs), _ = model3d.VIEWS[direction]
    return {ua: uv[0] * us, va: uv[1] * vs}


# Drill diameter (as Creo draws it) of the metric coarse taps, and the outer diameter of pipe threads.
METRIC = {2: 1.6, 2.5: 2.05, 3: 2.5, 4: 3.3, 5: 4.2, 6: 5.0, 8: 6.8, 10: 8.5, 12: 10.2, 14: 12.0, 16: 14.0}
PIPE = {"1/16": 7.72, "1/8": 9.73, "1/4": 13.16, "3/8": 16.66, "1/2": 20.96, "3/4": 26.44, "1": 33.25}


def _thread(circle, near):
    """Diameter (page pt) of the thread when a partial arc a little larger than the circle shares its centre."""
    cx, cy, r = circle[:3]
    for c in near:
        if c[5] < 340 and r * 1.05 < c[2] < r * 1.45 and np.hypot(c[0] - cx, c[1] - cy) < 0.15 * r + 0.05:
            return 2 * c[2]
    return None


def _tap_name(major, drill, pipe_notes):
    """'M5' or 'PT1/8'. A thread whose drill is no metric one is the pipe thread the notes name."""
    size = round(major)
    if pipe_notes and abs(METRIC.get(size, 0) - drill) > 0.3:
        kind, inch = min(pipe_notes, key=lambda n: abs(PIPE[n[1]] - major))
        if abs(PIPE[inch] - major) <= 0.15 * major:
            return kind + inch
    return f"M{size}"


def drawn_holes(view, report_view, page, k_pen, small_mm, pipe_notes=()):
    """Full circles in a placed view, smaller than `small_mm`, as model-space hole candidates.

    `hidden`: the circle is dashed. `inside`: the next larger solid circle around the same centre."""
    circles = page.get("circles")
    if circles is None or not len(circles) or "placement" not in report_view:
        return []
    x0, y0, x1, y1 = view["box"]
    k = report_view["placement"][2]
    inside = (circles[:, 0] >= x0) & (circles[:, 0] <= x1) & (circles[:, 1] >= y0) & (circles[:, 1] <= y1)
    near = circles[inside]
    full = near[(near[:, 5] >= 300) & (near[:, 3] >= 0.75 * k_pen)]
    full = full[np.argsort(-full[:, 2], kind="stable")]  # a larger circle comes before those inside it
    out = []
    for c in full:
        d = 2 * c[2] / k
        if not 0.8 <= d < small_mm:
            continue
        major = _thread(c, near)
        where = _to_model(c[0], c[1], report_view["placement"], report_view["direction"], report_view["turn"])
        cand = {"at": where, "diameter": round(d, 1), "tap": _tap_name(major / k, d, pipe_notes) if major else "",
                "scale": k, "view": report_view["id"], "hidden": bool(c[4]), "page_at": (c[0], c[1]),
                "inside": None, "thread": major}
        around = [o for o in out if o["hidden"] == cand["hidden"] and o["diameter"] > cand["diameter"]
                  and np.hypot(o["page_at"][0] - c[0], o["page_at"][1] - c[1]) < 0.1 * c[2] + 0.02]
        if major:  # a full circle as large as the thread is the chamfer at its mouth, not another hole
            mouth = [o for o in around if not o["tap"] and abs(o["diameter"] - major / k) <= 0.03 * major / k]
            out = [o for o in out if not any(o is m for m in mouth)]
            around = [o for o in around if not any(o is m for m in mouth)]
            if any(o["thread"] == major for o in around):
                continue  # the narrow end of a taper thread
        cand["inside"] = around[-1] if around else None
        out.append(cand)
    return out


TAP_NOTE = re.compile(r"(?:(\d+)\s*[xX×]\s*)?(?:(\d+)\s*-\s*)?M(\d+(?:\.\d+)?)(?:\s*[xX×]\s*[\d.]+)?\s*TAP"
                      r"(?:\s*(THRU|DP\s*([\d.]+)))?", re.I)
PIPE_NOTE = re.compile(r"\b(N?PT)\s*(\d+(?:/\d+)?)\s*\"|(\d+(?:/\d+)?)\s*\"\s*(N?PT)\b", re.I)
SIZE_NOTE = re.compile(r"^\s*(?:(\d+)\s*-\s*)?\D?\s*(\d+(?:\.\d+)?)\s*(THRU|DP\s*([\d.]+))\s*(?:\(.*)?$", re.I)


def pipe_notes(description):
    """Pipe threads named in the drawing: [('PT', '1/8')]."""
    found = {((a or d).upper(), b or c) for t in description["texts"] for a, b, c, d in PIPE_NOTE.findall(t["text"])}
    return sorted(n for n in found if n[1] in PIPE)


def _toleranced(texts):
    """A size with tolerances is stored in pieces: 'Ø5 +0.012' and, right of it on the same line, 'DP8.5'."""
    for t in texts:
        m = re.match(r"^\s*(?:[+-][\d.]+\s+)?(THRU|DP\s*[\d.]+)\s*$", t["text"], re.I)
        if not m or "at" not in t:
            continue
        for s in texts:
            size = re.match(r"^\D?\s*(\d+(?:\.\d+)?)\s*[+-]", s["text"])
            if size and s.get("page") == t.get("page") and s["view"] == t["view"] and abs(s["at"][1] - t["at"][1]) < 2 \
                    and 0 < t["at"][0] - s["at"][0] < 40:
                yield dict(t, text=f"{size[1]} {m[1]}")


def _from_behind(note, texts):
    """The note, or the bracket written under it, says the hole is made from the far side only."""
    under = [t["text"] for t in texts if t["text"].lstrip().startswith("(") and "at" in t and "at" in note
             and t.get("page") == note.get("page") and 0 < t["at"][1] - note["at"][1] < 15
             and abs(t["at"][0] - note["at"][0]) < 30]
    return any(re.search(r"후면\s*가공", t) and "전면" not in t for t in [note["text"], *under])


def notes(description):
    """Hole notes of the drawing: [{kind: 'tap'|'size', size, count, depth (0 = through, None = unsaid), view,
    behind (made from the far side)}]."""
    out = []
    for t in [*description["texts"], *_toleranced(description["texts"])]:
        text, first = t["text"], len(out)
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
        for n in out[first:]:
            n["behind"] = _from_behind(t, description["texts"])
    return out


def _pointed_at(cand, page, pointed):
    """(depth, number of holes the note counts) when a note's arrow ends on this very circle, else None."""
    for n in pointed:
        c, note = n["circle"], n["note"]
        if c is None or n["page"] != page or note["depth"] is None \
                or np.hypot(c[0] - cand["page_at"][0], c[1] - cand["page_at"][1]) > 0.15:
            continue
        size = note["diameter"] or 2 * c[2] / cand["scale"]
        if note["thread"] != cand["tap"] if note["thread"] or cand["tap"] else abs(size - cand["diameter"]) > 0.6:
            continue
        m = re.search(r"(?:(\d+)\s*[xX×]\s*)?(\d+)\s*-", n["text"])
        count = int(m[2]) if m else 1
        return note["depth"], {count, count * int(m[1] or 1) if m else 1}
    return None


def _depth(cand, hole_notes, only_here=False):
    """Depth the notes give this hole (0 = through), or None. A note in the same view wins.
    `only_here`: what the notes of this very view agree on, else None."""
    if cand["said"]:
        return cand["said"][0]
    if cand["tap"] and not cand["tap"].startswith("M"):
        match = []
    elif cand["tap"]:
        size = float(cand["tap"][1:])
        match = [n for n in hole_notes if n["kind"] == "tap" and abs(n["size"] - size) < 0.01 and n["depth"] is not None]
    else:
        match = [n for n in hole_notes if n["kind"] == "size" and abs(n["size"] - cand["diameter"]) <= 0.5]
    said = Counter(n["depth"] for n in match)
    match = [n for n in match if n["behind"] == cand["hidden"]] or match
    same = [n for n in match if n["view"] == cand["view"]]
    if only_here:
        return same[0]["depth"] if len({n["depth"] for n in same}) == 1 else None
    depths = Counter(n["depth"] for n in (same or match))
    if not depths:
        return None
    return max(depths, key=lambda d: (depths[d], said[d], d))


def _set_depth(hole, axis, sign, span, start, depth):
    """Run the hole through `span` of the ray, or `depth` deep from the face it enters."""
    entry, exit_ = (start[axis] + sign * t for t in span)
    if depth:
        exit_ = entry + sign * min(depth, abs(exit_ - entry))
    a, b = sorted((entry, exit_))
    hole["center"][axis], hole["depth"] = round(a, 2), round(b - a, 2)


def _sure(cand, hole_notes):
    """2: a note points at this hole. 1: the notes of its own detail agree. 0: from notes elsewhere, or none."""
    if cand["said"]:
        return 2
    return int(cand["role"] == "detail" and _depth(cand, hole_notes, only_here=True) is not None)


def _twins(made):
    """A note is written for one hole of a pattern, and a detail shows one of several equal parts.
    The depth holds for the equal holes of the part when the note counts at least as many, and for the other parts."""
    def kind(m):
        return m[0]["tap"], m[0]["diameter"], m[2][:2]

    for m in [m for m in made if m[3] == 2 and m[5]]:
        row = [q for q in made if q[1] is m[1] and kind(q) == kind(m)]
        if len(row) <= max(m[5]):
            for q in row:
                if q[3] < 2:
                    _set_depth(q[0], *q[2], m[0]["depth"])
                    q[3] = 2
    holes_of = {}
    for hole, part, *_ in made:
        holes_of.setdefault(part["id"], []).append((hole["tap"], hole["diameter"]))
    groups = {}
    for m in made:
        hole, part = m[:2]
        key = (part["shape"], tuple(sorted(round(abs(v), 1) for v in part["size"])), tuple(sorted(holes_of[part["id"]])),
               hole["tap"], hole["diameter"])
        groups.setdefault(key, []).append(m)
    for group in groups.values():
        top = max(m[3] for m in group)
        depths = {m[0]["depth"] for m in group if m[3] == top}
        own = {m[1]["id"] for m in group if m[3] == top}  # parts with a depth as sure as that keep theirs
        if top and len(depths) == 1:
            for hole, part, how, *_ in group:
                if part["id"] not in own:
                    _set_depth(hole, *how, next(iter(depths)))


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
            best = max(group, key=lambda q: q.get("explained", 0) + q.get("supported", 0))
            if abs(best["placement"][side] - r["placement"][side]) > off:  # page pt; less is ordinary play
                out[r["id"]][side] = best["placement"][side]
    return out


def _shift(mine, others):
    """How far (mm, on the view's two axes) a detail's holes lie off the same holes of a whole view."""
    axes = sorted(mine[0]["at"])
    p, q = (np.array([[c["at"][a] for a in axes] for c in side], float) for side in (mine, others))
    alike = np.array([[c["tap"] == o["tap"] and c["hidden"] == o["hidden"]
                       and abs(c["diameter"] - o["diameter"]) <= max(0.3, 0.05 * c["diameter"]) for o in others] for c in mine])
    off = q[None] - p[:, None]
    near = alike & (np.abs(off).max(axis=2) <= REACH)
    best = (0, 0.0, None)
    for d in np.unique(np.round(off[near], 2), axis=0):
        hits = int((alike & (np.abs(off - d).max(axis=2) <= 0.5)).any(axis=1).sum())
        best = max(best, (hits, -float(np.abs(d).max()), d.tolist()), key=lambda b: b[:2])
    return dict(zip(axes, best[2])) if best[0] >= max(2, 0.6 * len(mine)) else None


def placements(description, pages, report, small_mm=16):
    """{view id: placement}, exact enough for holes.

    A detail is a magnified piece of a whole view, but its place rests on what the AI said its middle is and can
    be 10 mm off; its holes would then be drilled a second time beside the real ones. Its pattern of holes is laid
    on that of the whole view seen the same way."""
    boxes = {v["id"]: v for v in description.get("views", [])}
    out = _aligned(report, boxes)
    pipes = pipe_notes(description)
    views, seen = {r["id"]: r for r in report["views"] if r["id"] in boxes and "placement" in r}, {}
    for vid, r in views.items():
        page = pages[boxes[vid]["page"] - 1]
        seen[vid] = drawn_holes(boxes[vid], dict(r, placement=out[vid]), page, page["pen"], small_mm, pipes)
    for vid, r in views.items():
        whole = [c for w, q in views.items() if q["direction"] == r["direction"] and q["role"] != "detail" for c in seen[w]]
        d = _shift(seen[vid], whole) if r["role"] == "detail" and len(seen[vid]) > 1 and whole else None
        if d:
            ox, oy, k = out[vid]
            zero = _to_model(0, 0, (ox, oy, k), r["direction"], r["turn"])
            step = [_to_model(0, 0, p, r["direction"], r["turn"]) for p in ((ox + 1, oy, k), (ox, oy + 1, k))]
            axes = sorted(d)
            turn = np.array([[s[a] - zero[a] for s in step] for a in axes])
            dx, dy = np.linalg.solve(turn, [d[a] for a in axes])
            out[vid] = [ox + float(dx), oy + float(dy), k]
    return out


def add(answer, description, pages, report, settings):
    """The answer with code-found small holes added to its parts, and how many were added."""
    small = settings.get("small_hole_mm", 16)
    parts = [model3d.normalize(p) for p in answer["parts"]]
    bodies = []
    for p in parts:
        try:
            bodies.append(_Body(p))
        except Exception:  # noqa: BLE001 - a part that cannot be built takes no holes
            bodies.append(None)
    boxes = {v["id"]: v for v in description["views"]}
    found = []
    placed = placements(description, pages, report, small)
    pipes = pipe_notes(description)
    pointed = holenotes.pointed_notes(pages)
    # Directions some whole view shows: a hole drawn dashed from the other side is solid there.
    shown = {r["direction"] for r in report["views"] if "placement" in r and r["role"] != "detail"}
    for r in report["views"]:
        info = boxes.get(r["id"])
        if not info or "placement" not in r:
            continue
        page = pages[info["page"] - 1]
        r = dict(r, placement=placed[r["id"]])
        for cand in drawn_holes(info, r, page, page["pen"], small, pipes):
            if cand["hidden"] and OPPOSITE[r["direction"]] in shown:
                continue
            cand["direction"], cand["role"] = r["direction"], r["role"]
            v = next((v for v in answer["views"] if v["id"] == r["id"]), {})
            sectioned = v.get("role") == "section" or (v.get("role") == "detail" and v.get("sectioned"))
            cand["cut"] = v.get("cut_position") if sectioned else None
            cand["said"] = _pointed_at(cand, info["page"], pointed)
            found.append(cand)
    # Main views first: their placement rests on many lines, so they give the position. A detail seen
    # later only sharpens the diameter and depth of a hole already found, or adds one no main view shows.
    # Hidden circles last: most are holes a view from another side has given already.
    found.sort(key=lambda c: (c["hidden"], c["role"] == "detail", -c["scale"]))
    hole_notes = notes(description)
    out = copy.deepcopy(answer)
    added, skipped = [], []
    made = []  # [hole, part, how it was drilled, how sure its depth is, view, holes counted by its note]
    for cand in found:
        (da, ds) = model3d.VIEWS[cand["direction"]][2]
        if cand["hidden"]:
            ds = -ds
        # A placement is good to about a point on paper: that many millimetres at that scale.
        tol = max(3.0, 1.5 / cand["scale"])
        start = [0.0, 0.0, 0.0]
        for a, v in cand["at"].items():
            start[a] = v
        start[da] = -ds * FAR
        cut = None if cand["hidden"] else cand["cut"]
        beyond = cand["inside"] and cand["inside"].get("exit")  # seen through a hole: what lies behind it

        def first_part(origin):
            best = None
            for j, body in enumerate(bodies):
                for a, b in body.spans(origin, da, ds) if body else ():
                    if (cut is None or (origin[da] + ds * a - cut) * ds >= -0.01) and \
                            (beyond is None or a >= beyond - 0.05) and (best is None or a < best[1][0]):
                        best = (j, (a, b))
            return best

        best = first_part(start)
        if beyond is not None and (best is None or best[1][0] > beyond + TOUCH):
            beyond = None  # nothing right behind: both circles are of the same part
            best = first_part(start)
        if best is None:
            continue
        i, ts = best
        here = _depth(cand, hole_notes)
        if here == 0 and not cand["tap"]:
            cand["exit"] = ts[1]
        # Already there, on this part (a hole at the same place on another part is another hole).
        if _explained(cand, out["parts"][i], da, tol) or \
                (cand["hidden"] and any(_explained(cand, p, da, tol) for p in out["parts"])):
            continue
        if cand["hidden"]:  # of a hole drawn solid in this very view, a dashed circle beside it is another one
            here_too = {id(m[0]) for m in made if m[4] == cand["view"]}
            same = _same_hole(cand, [a for a in added if id(a[1]) in here_too], da, 0.5) or \
                _same_hole(cand, [a for a in added if id(a[1]) not in here_too], da, tol)
        else:
            same = _same_hole(cand, [a for a in added if a[0] == out["parts"][i]["id"]], da, tol)
        if same is not None:
            entry = next(m for m in made if m[0] is same)
            if cand["role"] == "detail" and not cand["hidden"]:
                same["diameter"] = cand["diameter"]
            if (cand["role"] == "detail" or cand["said"]) and _sure(cand, hole_notes) > entry[3] and entry[2][:2] == (da, ds):
                _set_depth(same, da, ds, ts, start, _depth(cand, hole_notes, only_here=True))
                entry[3], entry[5] = _sure(cand, hole_notes), cand["said"] and cand["said"][1]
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
        hole = {"center": [round(v, 2) for v in start], "axis": "XYZ"[da], "diameter": cand["diameter"],
                "depth": 0, "tap": cand["tap"],
                "source": f"도면 {'점선 원(뒷면)' if cand['hidden'] else '원'} {cand['view']}"}
        _set_depth(hole, da, ds, ts, start, here)
        added.append((out["parts"][i]["id"], hole))
        made.append([hole, out["parts"][i], (da, ds, ts, start), _sure(cand, hole_notes), cand["view"],
                     cand["said"] and cand["said"][1]])
    _twins(made)
    by_part = {}
    for pid, hole in added:
        by_part.setdefault(pid, []).append(hole)
    for p in out["parts"]:
        p["holes"] = list(p.get("holes", [])) + by_part.get(p["id"], [])
    warnings = []
    if skipped:
        warnings.append(f"도면 원 {len(skipped)}개는 모델의 한 부품 면 안에 들어가지 않아 구멍으로 넣지 않음 "
                        "(부품 위치·크기가 도면과 다르거나 다른 부품의 구멍)")
    return out, len(added), warnings


def _same_hole(cand, added, depth_axis, tol):
    """A hole found earlier (in another view) at this place, of about this size."""
    def off(h):
        return max(abs(h["center"][a] - v) for a, v in cand["at"].items())

    near = [h for _, h in added if model3d.AXES[h["axis"]] == depth_axis
            and off(h) <= (tol if h["tap"] == cand["tap"] else min(tol, 1.0))  # a pin hole beside a tap is not the tap
            and abs(h["diameter"] - cand["diameter"]) <= max(1.0, 0.25 * cand["diameter"])]
    return min(near, key=lambda h: (h["tap"] != cand["tap"], round(off(h), 1), abs(h["diameter"] - cand["diameter"])),
               default=None)
