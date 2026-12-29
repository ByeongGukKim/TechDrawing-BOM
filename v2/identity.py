"""Are two parts the same item? Decided on the solids: how a part is described or turned does not matter.

`features(part)` reduces a part's solid to what defines its shape: the corners of its flat faces and its
cylinders (holes, taps, round bodies). `same(a, b)` looks for a turn (never a mirror image) that puts
every corner and every cylinder of one on the other. Only drawing-reading errors are allowed:
0.1 mm on sizes, 0.5 mm on hole positions.
"""

import re

import model3d
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

SIZE_TOL = 0.1  # mm: sizes, corners, diameters, hole depths
HOLE_TOL = 0.5  # mm: hole positions
EPS = 1e-6

COLOURS = [("WHITE", r"WHITE|WHTIE|백색|흰색"), ("GRAY", r"GRAY|GREY|회색"), ("투명", r"투명|CLEAR|TRANSPARENT"),
           ("BLACK", r"BLACK|흑색|검정"), ("IVORY", r"IVORY|아이보리")]


# ---------------------------------------------------------------- material
def _material(text):
    """(FM certified, colour, base) of a material note; thickness, pipe size and maker are not material."""
    s = re.sub(r"\([^)]*\)", " ", str(text or "")).upper()
    s = re.sub(r"\d+(\.\d+)?\s*T\b|\b\d+\s*A\b|\d+(\s*/\s*\d+)?\s*\"|\bPIPE\b", " ", s)
    fm = bool(re.search(r"\bFM", s))
    s = re.sub(r"\bFM\s*(인증)?", " ", s)
    colour = next((name for name, pat in COLOURS if re.search(pat, s)), "")
    for _, pat in COLOURS:
        s = re.sub(pat, " ", s)
    return fm, colour, " ".join(s.replace("C-PVC", "CPVC").split())


def material(text, title=""):
    """One spelling per material. What a part's note leaves out (colour, FM) comes from the title block
    when it is the same base material: 'PVC 10T' in an 'FM인증 WHITE PVC' drawing is that PVC."""
    fm, colour, base = _material(text)
    title_fm, title_colour, title_base = _material(title)
    if base in ("", title_base) and title_base and colour in ("", title_colour):
        fm, colour, base = fm or title_fm, title_colour, title_base
    return " ".join(x for x in ("FM인증" if fm else "", colour, base) if x) or "미상"


# ---------------------------------------------------------------- shape
def _explore(shape, kind):
    it = TopExp_Explorer(shape, kind)
    while it.More():
        yield it.Current()
        it.Next()


def _area(face):
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return props.Mass()


def _points(shape):
    return [BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)).Coord() for v in _explore(shape, TopAbs_VERTEX)]


def _unique(points, digits=4):
    p = np.asarray(points, float).reshape(-1, 3)
    return p[np.unique(np.round(p, digits) + 0.0, axis=0, return_index=True)[1]] if len(p) else p


def _tap(part, a, b, r):
    """Tap size of the hole whose cylinder runs from a to b."""
    axis = (b - a) / max(np.linalg.norm(b - a), EPS)
    for h in part.get("holes", []):
        d = np.zeros(3)
        d[model3d.AXES[h["axis"]]] = 1
        off = np.array(h["center"], float) - a
        if h.get("tap") and abs(d @ axis) > 0.999 and abs(h["diameter"] / 2 - r) < 0.02 \
                and np.linalg.norm(off - (off @ axis) * axis) < 0.02:
            along = off @ axis
            if -0.5 < along < np.linalg.norm(b - a) + 0.5 or not h.get("depth"):
                return h["tap"]
    return ""


def features(part, shape=None):
    """Plain lists (can be stored as JSON), or None when the solid is unusable."""
    shape = model3d.solid(part) if shape is None else shape
    unify = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    unify.Build()
    shape = unify.Shape()
    volume = model3d.volume(shape)
    if volume < EPS:
        return None
    flats, cylinders, on_round = [], [], []
    for f in _explore(shape, TopAbs_FACE):
        face = TopoDS.Face_s(f)
        surface = BRepAdaptor_Surface(face)
        reverse = face.Orientation() == TopAbs_REVERSED
        if surface.GetType() == GeomAbs_Plane:
            n = np.array(surface.Plane().Axis().Direction().Coord()) * (-1 if reverse else 1)
            edges = []
            for e in _explore(face, TopAbs_EDGE):
                curve = BRepAdaptor_Curve(TopoDS.Edge_s(e))
                if curve.GetType() == GeomAbs_Line:
                    d = np.subtract(curve.Value(curve.LastParameter()).Coord(), curve.Value(curve.FirstParameter()).Coord())
                    edges.append(d)
            flats.append({"n": n, "area": _area(face), "edges": _unique(edges)})
        elif surface.GetType() == GeomAbs_Cylinder:
            c = surface.Cylinder()
            p, d = np.array(c.Location().Coord()), np.array(c.Axis().Direction().Coord())
            *_, v0, v1 = BRepTools.UVBounds_s(face)
            a, b = p + v0 * d, p + v1 * d
            cylinders.append({"a": a, "b": b, "r": c.Radius(), "hole": reverse, "area": _area(face),
                              "tap": _tap(part, a, b, c.Radius()) if reverse else ""})
            on_round += _points(face)
    corners = _unique(_points(shape))
    if len(on_round) and len(corners):  # where a hole's rim starts is arbitrary; the cylinder says it all
        gap = np.linalg.norm(corners[:, None] - np.asarray(on_round)[None], axis=2).min(axis=1)
        corners = corners[gap > 1e-3]
    mid = np.mean(model3d.box_of(part), axis=0)
    return {"volume": volume, "surface": sum(f["area"] for f in flats) + sum(c["area"] for c in cylinders),
           "corners": (corners - mid).tolist(),
           "flats": [dict(f, n=f["n"].tolist(), edges=f["edges"].tolist()) for f in flats],
           "cylinders": [dict(c, a=(c["a"] - mid).tolist(), b=(c["b"] - mid).tolist()) for c in cylinders]}


def _anchor(f):
    """A point that turns with the part: the middle of its corners or, for a round part, of its widest cylinder."""
    if f["corners"]:
        return np.mean(f["corners"], axis=0)
    c = max(f["cylinders"], key=lambda c: c["r"])
    return (np.array(c["a"]) + c["b"]) / 2


def _frames(f, area=None, length=None, first=False):
    """Orthonormal frames (rows: face normal, direction in the face, their cross product) that belong to the
    shape. For the reference part (`first`) one frame; for the other every frame that could match it."""
    # The reference face is the largest one with a straight edge to take the direction from, if there is any.
    flats = sorted(f["flats"], key=lambda q: (not q["edges"], -q["area"]))
    out, centre = [], _anchor(f)
    for q in flats:
        if area is not None and abs(q["area"] - area[0]) > area[1]:
            continue
        n = np.array(q["n"])
        dirs = [(np.linalg.norm(e), np.array(e)) for e in q["edges"]]
        if not dirs:  # a disc or ring: toward a cylinder off the axis
            dirs = []
            for c in f["cylinders"]:
                d = (np.array(c["a"]) + c["b"]) / 2 - centre
                d -= (d @ n) * n
                if np.linalg.norm(d) > 1:
                    dirs.append((np.linalg.norm(d), d))
            dirs = dirs or [(0.0, np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))]))]
        if first:
            size, d = max(dirs, key=lambda e: e[0])
            d = d / np.linalg.norm(d)
            return np.array([n, d, np.cross(n, d)]), q["area"], size
        for size, d in dirs:
            if abs(size - length) <= 2 * HOLE_TOL:
                d = d / np.linalg.norm(d)
                for s in (1, -1):
                    out.append(np.array([n, s * d, np.cross(n, s * d)]))
    return out


def _paired(cost):
    """True when every row can take its own column (cost = True where they fit)."""
    if cost.shape[0] != cost.shape[1]:
        return False
    owner = [-1] * cost.shape[1]

    def place(i, seen):
        for j in np.flatnonzero(cost[i]):
            if j not in seen:
                seen.add(j)
                if owner[j] < 0 or place(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return all(place(i, set()) for i in range(cost.shape[0]))


def _arrays(f):
    c = f["cylinders"]
    return (np.array(f["corners"], float).reshape(-1, 3), np.array([q["a"] for q in c], float).reshape(-1, 3),
            np.array([q["b"] for q in c], float).reshape(-1, 3), np.array([q["r"] for q in c], float))


def _middle(corners, a, b):
    p = corners if len(corners) else np.vstack([a, b])
    return (p.min(axis=0) + p.max(axis=0)) / 2


def _alike(x, y):
    """Quick test that needs no turning."""
    if len(x["corners"]) != len(y["corners"]) or len(x["cylinders"]) != len(y["cylinders"]) \
            or len(x["flats"]) != len(y["flats"]):
        return False
    kinds = [sorted((c["hole"], c["tap"]) for c in f["cylinders"]) for f in (x, y)]
    if kinds[0] != kinds[1]:
        return False
    radii = [np.sort([c["r"] for c in f["cylinders"]]) for f in (x, y)]
    return bool(np.all(np.abs(radii[0] - radii[1]) <= SIZE_TOL / 2 + EPS)
                and abs(x["volume"] - y["volume"]) <= SIZE_TOL * max(x["surface"], y["surface"]))


def same(x, y):
    """True when one part can be turned (not mirrored) onto the other."""
    if x is None or y is None or not _alike(x, y):
        return False
    base, area, length = _frames(x, first=True)
    xc, xa, xb, xr = _arrays(x)
    yc, ya, yb, yr = _arrays(y)
    xc, xa, xb = xc @ base.T, xa @ base.T, xb @ base.T
    mid = _middle(xc, xa, xb)
    xc, xa, xb = xc - mid, xa - mid, xb - mid
    if len(xr):
        cx, cy = x["cylinders"], y["cylinders"]
        fit = np.array([[p["hole"] == q["hole"] and p["tap"] == q["tap"] and abs(p["r"] - q["r"]) <= SIZE_TOL / 2 + EPS
                         and abs(p["area"] - q["area"]) <= 0.02 * max(p["area"], q["area"]) + SIZE_TOL * 7 * p["r"]
                         for q in cy] for p in cx])
        axis = xb - xa
        axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), EPS)

    def ends_fit(p, q):
        d = q[None] - p[:, None]
        along = (d * axis[:, None]).sum(axis=2)
        side = np.linalg.norm(d - along[..., None] * axis[:, None], axis=2)
        return (np.abs(along) <= SIZE_TOL + EPS) & (side <= HOLE_TOL + EPS)

    for frame in _frames(y, (area, SIZE_TOL * x["surface"] ** 0.5 * 4 + 0.02 * area), length):
        c, a, b = yc @ frame.T, ya @ frame.T, yb @ frame.T
        mid = _middle(c, a, b)
        c, a, b = c - mid, a - mid, b - mid
        if len(c) and not _paired(np.linalg.norm(xc[:, None] - c[None], axis=2) <= SIZE_TOL + EPS):
            continue
        if len(xr) and not _paired(fit & ((ends_fit(xa, a) & ends_fit(xb, b)) | (ends_fit(xa, b) & ends_fit(xb, a)))):
            continue
        return True
    return False


def group(parts, title=""):
    """[(members, material, features)]: the parts of one drawing gathered into items, in order of appearance.
    `title` is the drawing's title-block material."""
    out = []
    for p in parts:
        f, m = features(p), material(p["material"], title)
        for members, other, g in out:
            if m == other and (same(g, f) if f and g else p is members[0]):
                members.append(p)
                break
        else:
            out.append(([p], m, f))
    return out
