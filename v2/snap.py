"""Put parts exactly on the lines of the drawing.

The AI places parts to about a millimetre; the drawing's lines are exact. A part whose two opposite edges
both have a drawn line the same small way off is moved there. Holes are read from the drawing afterwards, so a
part left 1 mm off would get its holes 1 mm off its edges, and count as a different part from its twins.

A size normally comes from a written dimension and is not touched. Only where the AI notes that it estimated
the part from the scale of the drawing do its edges, and those of its cutouts, go to the drawn lines one by one.
"""

import copy
import re

import numpy as np

import model3d
import verify

REACH = 3.0  # mm: further off is another line, or a wrong reading for the AI to correct
EXACT = 0.25  # mm: closer than this is in place
SEEN = 0.8  # share of an edge that a drawn line must cover
LARGE = 10.0  # mm: beside a shorter edge, or across a narrower slot, any line within reach may be another one
ESTIMATED = re.compile("추정|축척|비율")


def _lines(view, info, page):
    """The drawn lines of a view along the model axes: {axis: [value on it, start, end across it]}, in mm."""
    ox, oy, k = view["placement"]
    seg = verify._segments_in(page, info["box"])[0][:, :4]
    back = {0: 0, 90: 270, 180: 180, 270: 90}[view["turn"]]
    ends = [verify._turn(np.column_stack([(seg[:, i] - ox) / k, (oy - seg[:, i + 1]) / k]), back) for i in (0, 2)]
    (ua, us), (va, vs), _ = model3d.VIEWS[view["direction"]]
    a, b = (e * [us, vs] for e in ends)
    out = {}
    for axis, i in ((ua, 0), (va, 1)):
        straight = (np.abs(a[:, i] - b[:, i]) < 0.05) & (np.abs(a[:, 1 - i] - b[:, 1 - i]) > 0.5)
        p, q = a[straight], b[straight]
        out[axis] = np.column_stack([(p[:, i] + q[:, i]) / 2, np.minimum(p[:, 1 - i], q[:, 1 - i]),
                                     np.maximum(p[:, 1 - i], q[:, 1 - i])])
    return out


def _cover(lines, value, lo, hi):
    """Share of the edge at `value` from lo to hi that has a drawn line on it."""
    near = lines[np.abs(lines[:, 0] - value) <= EXACT]
    total, end = 0.0, lo
    for _, a, b in sorted(near.tolist(), key=lambda s: s[1]):
        total += max(0.0, min(b, hi) - max(a, end))
        end = max(end, min(b, hi))
    return total / max(hi - lo, 1e-6)


def _seen(lines, part, axis, other):
    """What one view says of a part along one axis: 0 when an edge is in place, the way to go, or None."""
    lo, hi = part["position"][axis], part["position"][axis] + part["size"][axis]
    a, b = part["position"][other], part["position"][other] + part["size"][other]
    if max(_cover(lines, e, a, b) for e in (lo, hi)) >= SEEN / 2:
        return 0.0
    ways = {round(float(v) - lo, 1) for v in lines[np.abs(lines[:, 0] - lo) <= REACH, 0]}
    good = [w for w in ways if min(_cover(lines, lo + w, a, b), _cover(lines, hi + w, a, b)) >= SEEN]
    return min(good, key=abs) if good else None


def _main_views(report, description, pages):
    """[(lines, its two (axis, other axis))] of the main views. Details do not count: they are placed on the
    sheet by the very part they show."""
    boxes = {v["id"]: v for v in description["views"]}
    out = []
    for view in report["views"]:
        if "placement" in view and view["id"] in boxes and view["role"] != "detail":
            info = boxes[view["id"]]
            a, b = [axis for axis, _ in model3d.VIEWS[view["direction"]][:2]]
            out.append((_lines(view, info, pages[info["page"] - 1]), ((a, b), (b, a))))
    return out


def moves(parts, views):
    """{part id: [dx, dy, dz]} for the parts that the main views want moved, all by the same amount."""
    votes = {}
    for lines, axes in views:
        for part in parts:
            for axis, other in axes:
                way = _seen(lines[axis], part, axis, other)
                if way is not None:
                    votes.setdefault((part["id"], axis), []).append(way)
    out = {}
    for (pid, axis), ways in votes.items():
        away = [w for w in ways if w]
        # another line of the drawing may lie under an edge by chance, so one view in four may disagree
        if away and max(away) - min(away) <= EXACT and len(away) >= 3 * (len(ways) - len(away)):
            out.setdefault(pid, [0.0, 0.0, 0.0])[axis] = float(np.median(away))
    return out


def shifted(part, by):
    """The part moved as a whole, with its outline, cutouts and holes."""
    part = copy.deepcopy(part)
    add = lambda q: [round(v + d, 3) for v, d in zip(q, by)]
    part["position"] = add(part["position"])
    a, b = model3d.across(part["axis"])
    part["profile"] = [[round(p + by[a], 3), round(q + by[b], 3)] for p, q in part.get("profile") or []]
    part["cutouts"] = [{"min": add(c["min"]), "max": add(c["max"])} for c in part.get("cutouts", [])]
    part["holes"] = [dict(h, center=add(h["center"])) for h in part.get("holes", [])]
    return part


def _ends(lines, lo, hi, a, b):
    """How far the two edges of a stretch are from their drawn lines, or None when one of them has none."""
    if min(hi - lo, b - a) < LARGE:
        return None
    out = []
    for e in (lo, hi):
        if _cover(lines, e, a, b) >= SEEN / 2:
            out.append(0.0)
            continue
        ways = {round(float(v) - e, 1) for v in lines[np.abs(lines[:, 0] - e) <= REACH, 0]}
        good = [w for w in ways if _cover(lines, e + w, a, b) >= SEEN]
        if not good:
            return None
        out.append(min(good, key=abs))
    return out


def fitted(part, views):
    """A box whose size the AI estimated, with its edges and those of its cutouts on the drawn lines."""
    lo = list(part["position"])
    hi = [p + s for p, s in zip(lo, part["size"])]
    stretches = [(lo, hi)] + [([min(p) for p in zip(c["min"], c["max"])], [max(p) for p in zip(c["min"], c["max"])])
                              for c in part.get("cutouts", [])]
    new = copy.deepcopy(stretches)
    for (old_lo, old_hi), (new_lo, new_hi) in zip(stretches, new):
        for axis in range(3):
            ways = [_ends(lines[axis], old_lo[axis], old_hi[axis], old_lo[other], old_hi[other])
                    for lines, axes in views for ax, other in axes if ax == axis]
            ways = [w for w in ways if w is not None]
            away = np.array([w for w in ways if any(w)])
            if len(away) and np.ptp(away, axis=0).max() <= EXACT and len(away) >= 3 * (len(ways) - len(away)):
                by = np.median(away, axis=0)
                new_lo[axis] = round(old_lo[axis] + float(by[0]), 3)
                new_hi[axis] = round(old_hi[axis] + float(by[1]), 3)
    # a cutout that ran to the edge of the part, or past it, still does
    for (c_lo, c_hi), (n_lo, n_hi) in zip(stretches[1:], new[1:]):
        for axis in range(3):
            if c_lo[axis] <= lo[axis]:
                n_lo[axis] = round(c_lo[axis] + new[0][0][axis] - lo[axis], 3)
            if c_hi[axis] >= hi[axis]:
                n_hi[axis] = round(c_hi[axis] + new[0][1][axis] - hi[axis], 3)
    if new == stretches or any(b - a <= 0 for s in new for a, b in zip(*s)):
        return part
    (lo, hi), cuts = new[0], new[1:]
    return dict(copy.deepcopy(part), position=lo, size=[round(b - a, 3) for a, b in zip(lo, hi)],
                cutouts=[{"min": a, "max": b} for a, b in cuts])


def snap(answer, report, description, pages):
    """The answer with its parts on the drawn lines, the moves made, and {part id: [old size, new size]}."""
    views = _main_views(report, description, pages)
    parts = [model3d.normalize(p) for p in answer["parts"]]
    moved = moves(parts, views)
    parts = [shifted(p, moved[p["id"]]) if p["id"] in moved else p for p in parts]
    resized = {}
    for i, p in enumerate(parts):
        if p["shape"] == "box" and ESTIMATED.search(p.get("note", "")):
            parts[i] = fitted(p, views)
            if parts[i] is not p:
                resized[p["id"]] = [p["size"], parts[i]["size"]]
    return dict(answer, parts=parts), moved, resized
