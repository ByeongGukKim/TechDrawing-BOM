"""Put parts exactly on the lines of the drawing.

The AI places parts to about a millimetre; the drawing's lines are exact. A part whose two opposite edges
both have a drawn line the same small way off is moved there. Its size is never changed. Holes are
read from the drawing afterwards, so a part left 1 mm off would get its holes 1 mm off its edges, and count
as a different part from its twins.
"""

import copy

import numpy as np

import model3d
import verify

REACH = 3.0  # mm: further off is another line, or a wrong reading for the AI to correct
EXACT = 0.25  # mm: closer than this is in place
SEEN = 0.8  # share of an edge that a drawn line must cover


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


def moves(parts, report, description, pages):
    """{part id: [dx, dy, dz]} for the parts that the main views want moved, all by the same amount. Details do
    not count: they are placed on the sheet by the very part they show."""
    boxes = {v["id"]: v for v in description["views"]}
    votes = {}
    for view in report["views"]:
        if "placement" not in view or view["id"] not in boxes or view["role"] == "detail":
            continue
        info = boxes[view["id"]]
        lines = _lines(view, info, pages[info["page"] - 1])
        axes = [axis for axis, _ in model3d.VIEWS[view["direction"]][:2]]
        for part in parts:
            for axis, other in (axes, axes[::-1]):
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


def snap(answer, report, description, pages):
    """The answer with its parts on the drawn lines, and the moves made."""
    parts = [model3d.normalize(p) for p in answer["parts"]]
    found = moves(parts, report, description, pages)
    return dict(answer, parts=[shifted(p, found[p["id"]]) if p["id"] in found else p for p in parts]), found
