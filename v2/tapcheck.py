"""Which parts have holes or taps that do not agree with the drawing's notes?

Two parts that differ only by a tap get different IDs only if that tap is on the right part, so a person has
to see which parts are in doubt. A hole note ("18-M6 TAP DP12.5") stands on a line whose leader ends in an arrow
on the hole's circle; that circle is one exact place in the model. Counts are not compared: a note is often
written for one of many equal blocks.

`mark` checks, for every part:
- the hole each note points at: is it there, on a part, with that thread or diameter and that depth;
- every tapped circle in the drawing, hidden ones too: is there a hole at that place at all;
- thread sizes that no note mentions, and taps far deeper than any note says;
- a part whose notes give one thread two depths: are there as many holes of each depth as the notes count;
- pipe threads drawn from the side, which have no circle: does the part there have a pipe thread.
"""

import re

import numpy as np
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_IN, TopAbs_ON

import holes
import model3d
from holenotes import pipe_size, pointed_notes, read_note  # noqa: F401

SIZE_TOL = 0.6  # mm: a hole is this diameter
DEPTH_TOL = 0.3  # mm
FAR = 1e5

USUAL = {2, 2.5, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24}  # metric taps in everyday use
PIPE_MM = {"1/8": 9.7, "1/4": 13.2, "3/8": 16.7, "1/2": 21.0, "3/4": 26.4, "1": 33.2}  # outer diameter of the thread
SAME_SPOT = 3.0  # mm: two views place one hole this closely


# ---------------------------------------------------------------- the model
class _Model:
    def __init__(self, parts):
        self.parts = parts
        self.shapes, self.rays = {}, {}
        self.boxes = [model3d.box_of(p) for p in parts]

    def shape(self, i):
        """The solid without its holes, so that a ray does not pass through a hole into the part behind."""
        if i not in self.shapes:
            try:
                self.shapes[i] = model3d.solid(dict(self.parts[i], holes=[]))
            except Exception:  # noqa: BLE001 - a part that cannot be built cannot be checked
                self.shapes[i] = None
        return self.shapes[i]

    def along(self, at, axis, sign, cut=None):
        """[(part index, entry, exit)] in the order a ray through `at` along sign * axis meets material."""
        origin, way = [0.0] * 3, [0.0] * 3
        for a, v in at.items():
            origin[a] = v
        origin[axis], way[axis] = -sign * FAR, float(sign)
        out = []
        for i, (lo, hi) in enumerate(self.boxes):
            if any(not lo[a] <= v <= hi[a] for a, v in at.items()) or self.shape(i) is None:
                continue
            if i not in self.rays:
                self.rays[i] = IntCurvesFace_ShapeIntersector()
                self.rays[i].Load(self.shape(i), 1e-6)
            it = self.rays[i]
            it.Perform(gp_Lin(gp_Pnt(*origin), gp_Dir(*way)), 0.0, 2 * FAR)
            ts = sorted(it.WParameter(n) for n in range(1, it.NbPnt() + 1))
            for a, b in zip(ts[::2], ts[1::2]):
                a, b = origin[axis] + sign * a, origin[axis] + sign * b
                if cut is None or (b - cut) * sign > 0.01:
                    out.append((i, a, b))
        return sorted(out, key=lambda h: sign * h[1])

    def holes_at(self, at, axis, tol):
        """[(part index, hole)] about this axis at this place, nearest first."""
        out = []
        for i, p in enumerate(self.parts):
            for h in p.get("holes", []):
                if model3d.AXES[h["axis"]] == axis:
                    off = max(abs(h["center"][a] - v) for a, v in at.items())
                    if off <= tol:
                        out.append((off, i, h))
        return [(i, h) for _, i, h in sorted(out, key=lambda q: q[0])]

    def depth(self, i, h):
        """(depth of the hole, material there): a depth of 0 in the model means all the way through."""
        k = model3d.AXES[h["axis"]]
        at = {a: h["center"][a] for a in range(3) if a != k}
        mine = [abs(b - a) for j, a, b in self.along(at, k, 1) if j == i]
        thick = max(mine) if mine else self.boxes[i][1][k] - self.boxes[i][0][k]
        return (h["depth"] if h.get("depth", 0) > 0 else thick), thick


class _Views:
    def __init__(self, answer, description, pages, report):
        said = {v["id"]: v for v in answer.get("views", [])}
        self.views = []
        placed = {r["id"]: r for r in report.get("views", []) if "placement" in r and r.get("direction") in model3d.VIEWS}
        exact = holes.placements(description, pages, report) if placed else {}
        placed = {vid: dict(r, placement=exact[vid]) for vid, r in placed.items() if vid in exact}
        for v in description.get("views", []):
            r, a = placed.get(v["id"]), said.get(v["id"], {})
            sectioned = a.get("role") == "section" or (a.get("role") == "detail" and a.get("sectioned"))
            self.views.append({"id": v["id"], "page": v["page"], "box": v["box"], "report": r,
                               "cut": a.get("cut_position") if sectioned else None})

    def at(self, page, x, y):
        """The placed view this page point belongs to. A detail drawn inside a big view's box wins there."""
        inside = [v for v in self.views if v["page"] == page and v["box"][0] - 1 <= x <= v["box"][2] + 1
                  and v["box"][1] - 1 <= y <= v["box"][3] + 1]
        inside.sort(key=lambda v: (v["box"][2] - v["box"][0]) * (v["box"][3] - v["box"][1]))
        return inside[0] if inside and inside[0]["report"] else None

    @staticmethod
    def place(view, x, y):
        """(place in the model across the view, axis looked along, its sign, tolerance in mm)."""
        r = view["report"]
        axis, sign = model3d.VIEWS[r["direction"]][2]
        return holes._to_model(x, y, r["placement"], r["direction"], r.get("turn", 0)), axis, sign, \
            max(3.0, 1.5 / r["placement"][2])


def _threads(page):
    """Tapped holes drawn as circles: [(x, y, thread radius, hole radius, hidden)]."""
    c = page.get("circles")
    if c is None or not len(c):
        return []
    out = {}
    for q in c[c[:, 5] >= 300]:
        near = c[(np.hypot(c[:, 0] - q[0], c[:, 1] - q[1]) < 0.15 * q[2] + 0.05) & (c[:, 5] > 100) & (c[:, 5] < 200)
                 & (c[:, 2] > 1.05 * q[2]) & (c[:, 2] < 1.45 * q[2])]
        if len(near):
            t = near[np.argmin(near[:, 2])]
            key = (round(q[0], 1), round(q[1], 1), round(t[2], 1), bool(q[4]))
            if key not in out or q[2] > out[key][3]:
                out[key] = (float(q[0]), float(q[1]), float(t[2]), float(q[2]), bool(q[4]))
    return list(out.values())


# ---------------------------------------------------------------- the check
def _same_thread(tap, thread):
    if thread.startswith("PT"):
        return pipe_size(tap) == thread[2:]
    return str(tap or "").replace(" ", "").upper() == thread


def _hole_name(h):
    return f"{h['tap']} 탭" if h.get("tap") else f"Ø{h['diameter']:g} 구멍"


def _odd(tap, noted):
    """A thread no note mentions is in doubt when it is no usual metric size or could be a noted pipe thread."""
    if not noted or any(_same_thread(tap, t) for t in noted):
        return False
    m = re.fullmatch(r"M(\d+(?:\.\d+)?)", str(tap).replace(" ", ""))
    return not m or float(m.group(1)) not in USUAL or \
        any(abs(PIPE_MM.get(t[2:], 1e9) - float(m.group(1))) < 1 for t in noted if t.startswith("PT"))


class _Spots:
    """Places in the model, one per hole however many views show it."""

    def __init__(self):
        self.items = []

    def add(self, axis, at, value=None):
        """The entry of this place and `value`, new or known."""
        for s in self.items:
            if s["axis"] == axis and s["value"] == value and all(abs(s["at"][a] - v) <= SAME_SPOT for a, v in at.items()):
                return s
        self.items.append({"axis": axis, "at": at, "value": value})
        return self.items[-1]


def mark(answer, description, pages, report):
    """Set part["checks"] (short reasons, empty when in order) on every part; return what fits no single part."""
    parts = answer.get("parts", [])
    for p in parts:
        p["checks"] = []
    model, views = _Model(parts), _Views(answer, description, pages, report)
    reasons, gone, told = {}, _Spots(), _Spots()

    def flag(i, reason, spots=1):
        reasons[i, reason] = max(spots, reasons.get((i, reason), 0))

    depths = {}  # {(part, thread): {noted depth: holes counted by the notes}}
    notes = pointed_notes(pages)
    for n in notes:
        if n["circle"] is None:
            _side(n, model, views, flag)
        else:
            _pointed_hole(n, model, views, flag, gone, told, depths)
    noted = {n["note"]["thread"] for n in notes if n["note"]["thread"]}
    for i, p in enumerate(parts):
        for tap in sorted({h["tap"] for h in p.get("holes", []) if h.get("tap")}):
            if _odd(tap, noted) and not any(j == i and f"그 자리에 {tap} 탭" in r for j, r in reasons):
                flag(i, f"{tap} 탭은 도면 표기에 없는 규격")
    _depths(model, notes, depths, flag)
    _drawn(model, views, pages, flag, gone, told)
    warnings = _give(model, gone, flag)
    have = {h["tap"] for p in parts for h in p.get("holes", []) if h.get("tap")}
    for thread in sorted(noted):
        if not any(_same_thread(t, thread) for t in have):
            warnings.append(f"도면에 {thread} 나사 표기가 있으나 3D에는 없음")
    for (i, reason), count in reasons.items():
        parts[i]["checks"].append(reason + (f" ({count}곳)" if count > 1 else ""))
    return warnings


def _depths(model, notes, depths, flag):
    """Depths that no single note settles."""
    for (i, thread), by_depth in depths.items():
        if len(by_depth) < 2:
            continue
        mine = [model.depth(i, h) for h in model.parts[i].get("holes", []) if _same_thread(h.get("tap"), thread)]
        for want, count in by_depth.items():
            if sum(abs(d - (want or thick)) <= DEPTH_TOL for d, thick in mine) < min(count, len(mine)):
                said = "·".join("관통" if d == 0 else f"{d:g}" for d in sorted(by_depth))
                flag(i, f"{thread} 탭의 깊이 표기가 여러 가지({said})라 구멍마다 어느 깊이인지 확인 필요")
                break
    for i, p in enumerate(model.parts):
        for h in p.get("holes", []):
            size = re.fullmatch(r"M(\d+(?:\.\d+)?)", str(h.get("tap") or ""))
            if not size:
                continue
            depth, limit = model.depth(i, h)[0], 6 * float(size[1])
            if depth > limit and not any(n["note"]["thread"] == h["tap"] and (n["note"]["depth"] or 0) >= depth - DEPTH_TOL
                                         for n in notes):
                flag(i, f"{h['tap']} 탭이 깊이 {depth:g} mm로 너무 깊음, 도면의 깊이 표기 확인 필요")


def _pointed_hole(n, model, views, flag, gone, told, depths):
    """Compare the hole a note points at with the model's hole there."""
    note, c = n["note"], n["circle"]
    view = views.at(n["page"], c[0], c[1])
    if view is None:
        return
    at, axis, sign, tol = views.place(view, c[0], c[1])
    size = note["diameter"] or round(2 * c[2] / view["report"]["placement"][2], 1)
    name = f"{note['thread']} 탭" if note["thread"] else f"Ø{size:g} 구멍"
    here = model.holes_at(at, axis, tol)
    fit = [(i, h) for i, h in here if (_same_thread(h.get("tap"), note["thread"]) if note["thread"]
                                       else abs(h["diameter"] - size) <= SIZE_TOL)]
    if note["thread"]:
        told.add(axis, at)
    if not fit:
        if here:
            flag(here[0][0], f"도면의 {name}이 3D에 없음 (그 자리에 {_hole_name(here[0][1])})")
        elif note["thread"] or size < 16:
            _lose(gone, axis, at, name, view, sign, bool(c[4]), 1.0)
        return
    if note["depth"] is None:
        return
    if note["thread"]:
        m = re.search(r"(?:(\d+)\s*[xX×]\s*)?(\d+)\s*-", n["text"])
        by_depth = depths.setdefault((fit[0][0], note["thread"]), {})
        by_depth[note["depth"]] = by_depth.get(note["depth"], 0) + (int(m[1] or 1) * int(m[2]) if m else 1)
    worst = None
    for i, h in fit:
        depth, thick = model.depth(i, h)
        if abs(depth - (note["depth"] or thick)) <= DEPTH_TOL:
            return
        worst = worst or (i, depth, thick)
    i, depth, thick = worst
    want = "관통" if note["depth"] == 0 else f"깊이 {note['depth']:g}"
    flag(i, f"{name}: 도면은 {want}, 3D는 깊이 {round(depth, 1):g}")
    if note["depth"] > thick + DEPTH_TOL:  # too deep for this part: the hole is in the one behind it
        line = model.along(at, axis, sign, view["cut"])
        for a, b in zip(line, line[1:]):
            if a[0] == i and b[0] != i and abs(b[1] - a[2]) < 0.6 and abs(b[2] - b[1]) >= note["depth"] - DEPTH_TOL:
                flag(b[0], f"도면의 {name}({want})이 이 부품의 것일 수 있음 (3D는 {model.parts[i]['name']}에 있음)")
                break


def _side(n, model, views, flag):
    """A pipe thread drawn from the side: the arrow ends in the wall of the part that has it."""
    thread, tip = n["note"]["thread"], n["tip"]
    view = views.at(n["page"], *tip) if thread.startswith("PT") and tip is not None else None
    if view is None or view["cut"] is None:
        return
    at, axis, _, _ = views.place(view, *tip)
    point = [0.0] * 3
    for a, v in at.items():
        point[a] = v
    point[axis] = view["cut"]
    for i, (lo, hi) in enumerate(model.boxes):
        if np.any(np.array(point) < lo - 0.01) or np.any(np.array(point) > hi + 0.01) or model.shape(i) is None:
            continue
        if BRepClass3d_SolidClassifier(model.shape(i), gp_Pnt(*point), 0.01).State() in (TopAbs_IN, TopAbs_ON):
            if not any(_same_thread(h.get("tap"), thread) for h in model.parts[i].get("holes", [])):
                flag(i, f"도면의 {thread} 탭이 3D에 없음")
            return


def _drawn(model, views, pages, flag, gone, told):
    """Tapped circles of the drawing: is there a hole, and a thread, at each place?"""
    for k, page in enumerate(pages, 1):
        by_view = {}
        for t in _threads(page):
            view = views.at(k, t[0], t[1])
            if view:
                by_view.setdefault(view["id"], (view, []))[1].append((t, *views.place(view, t[0], t[1])))
        for view, found in by_view.values():
            mm = view["report"]["placement"][2]
            missing = []
            for (_, _, major, minor, hidden), at, axis, sign, tol in found:
                here = [(i, h) for i, h in model.holes_at(at, axis, tol) if not _nearer(h, at, [f[1] for f in found])]
                if not here:
                    missing.append((axis, at, f"M{round(2 * major / mm):g} 탭", view, sign, hidden, minor / mm))
                    continue
                # A thread arc can also share its centre with a much larger opening; that is another hole.
                bare = [(i, h) for i, h in here if 1.7 * minor / mm <= h["diameter"] <= 2.4 * major / mm]
                if bare and not hidden and 2 * major / mm <= 40 and not any(h.get("tap") for _, h in here) \
                        and not _known(told, axis, at):
                    flag(bare[0][0], f"도면은 나사가 있는 구멍, 3D는 {_hole_name(bare[0][1])}")
            if len(missing) == len(found) > 1 and view["report"].get("explained", 1) < 0.9:
                continue  # not one tap agrees: the view, not the holes, is out of place
            for m in missing:
                _lose(gone, *m)


def _known(told, axis, at):
    """A note already spoke about the hole at this place."""
    return any(s["axis"] == axis and s["value"] is None and all(abs(s["at"][a] - v) <= SAME_SPOT for a, v in at.items())
               for s in told.items)


def _nearer(hole, at, places):
    """Another tapped circle of the view lies clearly nearer to this hole: the hole is that one's."""
    def off(p):
        return max(abs(hole["center"][a] - v) for a, v in p.items())
    return min(off(p) for p in places) < off(at) - 0.5


def _lose(gone, axis, at, name, view, sign, hidden, radius):
    """Note a hole of the drawing that the model does not have, once however many views show it."""
    entry = gone.add(axis, at, name)
    entry.setdefault("seen", []).append((sign, view["cut"], hidden, radius))


def _give(model, gone, flag):
    """Give each missing hole to its part. Returns warnings for those whose part cannot be told.

    A visible circle lies on the first part the view meets. A hidden one may be in any part along the line; it is
    given only when there is one, or one that has a twin with this very thread."""
    counts, unsure = {}, {}
    for s in gone.items:
        i, others = None, []
        for sign, cut, hidden, radius in sorted(s["seen"], key=lambda q: (q[2], q[1] is not None)):
            line = [h[0] for h in model.along(s["at"], s["axis"], sign, cut)]
            if not hidden:
                i = _owner(model, s, sign, cut, radius)
            elif len(set(line)) == 1:
                i = line[0]
            else:
                twins = [j for j in dict.fromkeys(line) if _twin_has(model, j, s["value"])]
                i = twins[0] if len(twins) == 1 else None
            if i is not None:
                break
            others = others or list(dict.fromkeys(line))
        if i is not None:
            counts[i, s["value"]] = counts.get((i, s["value"]), 0) + 1
        else:
            unsure.setdefault(s["value"], []).append(others)
    for (i, name), n in counts.items():
        flag(i, f"도면의 {name}이 3D에 없음", n)
    out = []
    for name, lines in unsure.items():
        ids = list(dict.fromkeys(model.parts[j]["id"] for line in lines for j in line))
        out.append(f"도면의 {name} {len(lines)}개가 3D에 없는데 어느 부품의 것인지 정하지 못함"
                   + (f" (후보: {', '.join(ids[:8])}{' 등' if len(ids) > 8 else ''})" if ids else ""))
    return out


def _owner(model, spot, sign, cut, radius):
    """The first part the view meets here, when the whole circle lies on its face."""
    at, axis = spot["at"], spot["axis"]
    line = model.along(at, axis, sign, cut)
    if not line:
        return None
    for a in at:
        for s in (-1, 1):
            rim = model.along({**at, a: at[a] + s * 0.9 * radius}, axis, sign, cut)
            if not rim or rim[0][0] != line[0][0] or abs(rim[0][1] - line[0][1]) > 0.5:
                return None
    return line[0][0]


def _twin_has(model, i, name):
    """Another part of the same size has a hole of this name."""
    size = np.sort(model.boxes[i][1] - model.boxes[i][0])
    return any(j != i and np.all(np.abs(np.sort(hi - lo) - size) < 0.5)
               and any(_hole_name(h) == name for h in model.parts[j].get("holes", []))
               for j, (lo, hi) in enumerate(model.boxes))
