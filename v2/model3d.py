"""Solids from the interpreted parts, their projections onto drawing views, clashes and contacts.

Coordinates (mm): X = width (left to right in the front view), Y = depth (front to back),
Z = height (bottom to top). A part is given by its bounding box: `position` is the minimum corner,
`size` the extent. A cylinder fills the box: its axis runs along `axis`, its diameter is the box
size across the axis.
"""

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.GeomAbs import GeomAbs_Line
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound

AXES = {"X": 0, "Y": 1, "Z": 2}
# Screen axes (u right, v up) of each view, as signed model axes; and the axis the eye looks along.
VIEWS = {
    "front": ((0, 1), (2, 1), (1, 1)),
    "back": ((0, -1), (2, 1), (1, -1)),
    "top": ((0, 1), (1, 1), (2, -1)),
    "bottom": ((0, 1), (1, -1), (2, 1)),
    "right": ((1, 1), (2, 1), (0, -1)),
    "left": ((1, -1), (2, 1), (0, 1)),
}


def across(axis):
    """The two model axes of a profile drawn across `axis`, in ascending order."""
    k = AXES[axis]
    return [i for i in range(3) if i != k]


def profile_area(points):
    p = np.asarray(points, float)
    return abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2


def normalize(part):
    """A prism's box follows its profile, so position and size can never disagree with it."""
    pts = part.get("profile") or []
    if part["shape"] == "prism" and len(pts) >= 3 and all(len(q) == 2 for q in pts):
        a, b = across(part["axis"])
        pts = np.asarray(part["profile"], float)
        pos, size = list(part["position"]), list(part["size"])
        pos[a], pos[b] = float(pts[:, 0].min()), float(pts[:, 1].min())
        size[a], size[b] = float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))
        part["position"], part["size"] = pos, size
    return part


def _prism(lo, hi, axis, profile):
    k = AXES[axis]
    a, b = across(axis)
    poly = BRepBuilderAPI_MakePolygon()
    for pa, pb in profile:
        p = [0.0, 0.0, 0.0]
        p[k], p[a], p[b] = lo[k], pa, pb
        poly.Add(gp_Pnt(*p))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    vec = [0.0, 0.0, 0.0]
    vec[k] = hi[k] - lo[k]
    return BRepPrimAPI_MakePrism(face, gp_Vec(*vec)).Shape()


def box_of(part):
    lo = np.array(part["position"], float)
    return lo, lo + np.abs(np.array(part["size"], float))


def _dir(axis):
    d = [0.0, 0.0, 0.0]
    d[AXES[axis]] = 1.0
    return gp_Dir(*d)


def _cylinder(lo, hi, axis, diameter=None):
    k = AXES[axis]
    other = [i for i in range(3) if i != k]
    size = hi - lo
    d = diameter if diameter else min(size[other[0]], size[other[1]])
    base = (lo + hi) / 2
    base[k] = lo[k]
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*base), _dir(axis)), d / 2, size[k]).Shape()


def solid(part):
    lo, hi = box_of(part)
    if part["shape"] == "cylinder":
        shape = _cylinder(lo, hi, part["axis"])
        if part.get("inner_diameter", 0) > 0:
            shape = BRepAlgoAPI_Cut(shape, _cylinder(lo, hi, part["axis"], part["inner_diameter"])).Shape()
    elif part["shape"] == "prism":
        shape = _prism(lo, hi, part["axis"], part["profile"])
    else:
        shape = BRepPrimAPI_MakeBox(gp_Pnt(*lo), *(hi - lo)).Shape()
    for cut in part.get("cutouts", []):
        a = np.minimum(cut["min"], cut["max"])
        b = np.maximum(cut["min"], cut["max"])
        if np.all(b - a > 0.01):
            shape = BRepAlgoAPI_Cut(shape, BRepPrimAPI_MakeBox(gp_Pnt(*a), *(b - a)).Shape()).Shape()
    for hole in part.get("holes", []):
        k = AXES[hole["axis"]]
        c = np.array(hole["center"], float)
        a, b = c.copy(), c.copy()
        if hole.get("depth", 0) > 0:
            a[k] -= 0.01
            b[k] += hole["depth"]
        else:
            a[k], b[k] = lo[k] - 1, hi[k] + 1
        r = hole["diameter"] / 2
        span = np.array([r, r, r])
        span[k] = 0
        tool = _cylinder(a - span, b + span, hole["axis"], hole["diameter"])
        shape = BRepAlgoAPI_Cut(shape, tool).Shape()
    return shape


def volume(shape):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return abs(props.Mass())


def mesh(shape):
    BRepMesh_IncrementalMesh(shape, 0.3, False, 0.3, False)
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    verts, indices = [], []
    while faces.More():
        face = TopoDS.Face_s(faces.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            offset = len(verts) - 1
            for i in range(1, tri.NbNodes() + 1):
                verts.append(tri.Node(i).Transformed(loc.Transformation()).Coord())
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                if face.Orientation() == TopAbs_REVERSED:
                    b, c = c, b
                indices.extend((offset + a, offset + b, offset + c))
        faces.Next()
    return np.round(verts, 3), indices


def edges(shape, steps=16):
    """End points of the edge strokes, two rows per stroke, without the seams of cylinders."""
    lines, seams = {}, set()
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        face = TopoDS.Face_s(faces.Current())
        found = TopExp_Explorer(face, TopAbs_EDGE)
        while found.More():
            edge = TopoDS.Edge_s(found.Current())
            curve = BRepAdaptor_Curve(edge)
            n = 1 if curve.GetType() == GeomAbs_Line else steps
            p = np.array([curve.Value(t).Coord() for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), n + 1)])
            key = tuple(np.round([*p.min(axis=0), *p.max(axis=0)], 1))  # every edge comes up once per face
            lines[key] = p
            if BRep_Tool.IsClosed_s(edge, face):
                seams.add(key)
            found.Next()
        faces.Next()
    kept = [np.stack([p[:-1], p[1:]], axis=1).reshape(-1, 3) for key, p in lines.items() if key not in seams]
    return np.concatenate(kept) if kept else np.zeros((0, 3))


def step(shapes):
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for s in shapes:
        builder.Add(compound, s)
    writer = STEPControl_Writer()
    if writer.Transfer(compound, STEPControl_AsIs) != IFSelect_RetDone:
        raise ValueError("STEP 변환 실패")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "assembly.step"
        if writer.Write(str(path)) != IFSelect_RetDone:
            raise ValueError("STEP 저장 실패")
        return path.read_bytes()


def clashes(parts, shapes, limit):
    """Pairs whose solids share more than `limit` mm³."""
    found = []
    boxes = [box_of(p) for p in parts]
    for i, j in combinations(range(len(parts)), 2):
        (a0, a1), (b0, b1) = boxes[i], boxes[j]
        if np.any(np.minimum(a1, b1) - np.maximum(a0, b0) <= 0.01):
            continue
        common = BRepAlgoAPI_Common(shapes[i], shapes[j])
        if common.IsDone():
            v = volume(common.Shape())
            if v > limit:
                found.append((parts[i]["id"], parts[j]["id"], round(v)))
    return found


def loose(parts, gap):
    """Groups of parts that touch each other; more than one group means a part floats."""
    boxes = [box_of(p) for p in parts]
    n = len(parts)
    link = list(range(n))

    def root(i):
        while link[i] != i:
            link[i] = link[link[i]]
            i = link[i]
        return i

    for i, j in combinations(range(n), 2):
        (a0, a1), (b0, b1) = boxes[i], boxes[j]
        if np.all(np.minimum(a1, b1) - np.maximum(a0, b0) >= -gap):
            link[root(i)] = root(j)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(parts[i]["id"])
    return sorted(groups.values(), key=len, reverse=True)


def _uv(points, direction):
    (ua, us), (va, vs), _ = VIEWS[direction]
    p = np.asarray(points, float)
    return np.column_stack([p[..., ua] * us, p[..., va] * vs])


def _rect(lo, hi, direction):
    corners = np.array([[lo[0], lo[1], lo[2]], [hi[0], hi[1], hi[2]]])
    uv = _uv(corners, direction)
    (u0, v0), (u1, v1) = uv.min(axis=0), uv.max(axis=0)
    return [[(u0, v0), (u1, v0), (u1, v1), (u0, v1), (u0, v0)]]


def _circle(center, r, direction, n=48):
    c = _uv([center], direction)[0]
    t = np.linspace(0, 2 * np.pi, n + 1)
    return [list(zip(c[0] + r * np.cos(t), c[1] + r * np.sin(t)))]


def _clip(lo, hi, direction, cut):
    """Keep only what lies behind a section plane."""
    if cut is None:
        return lo, hi
    _, _, (k, sign) = VIEWS[direction]
    lo, hi = lo.copy(), hi.copy()
    if sign > 0:
        lo[k] = max(lo[k], cut)
    else:
        hi[k] = min(hi[k], cut)
    return (lo, hi) if hi[k] - lo[k] > 0.01 else None


def outline(part, direction, cut=None):
    """Polylines (u, v in mm) that the part adds to a view."""
    lo, hi = box_of(part)
    clipped = _clip(lo, hi, direction, cut)
    if clipped is None:
        return []
    lo, hi = clipped
    _, _, (depth, _) = VIEWS[direction]
    lines = []
    if part["shape"] == "cylinder" and AXES[part["axis"]] == depth:
        k = AXES[part["axis"]]
        other = [i for i in range(3) if i != k]
        size = hi - lo
        center = (lo + hi) / 2
        lines += _circle(center, min(size[other[0]], size[other[1]]) / 2, direction)
        if part.get("inner_diameter", 0) > 0:
            lines += _circle(center, part["inner_diameter"] / 2, direction)
    elif part["shape"] == "prism":
        k = AXES[part["axis"]]
        a, b = across(part["axis"])
        pts = list(part["profile"]) + [part["profile"][0]]
        if k == depth:
            p3 = np.zeros((len(pts), 3))
            p3[:, a], p3[:, b] = [p[0] for p in pts], [p[1] for p in pts]
            lines.append([tuple(x) for x in _uv(p3, direction)])
        else:
            lines += _rect(lo, hi, direction)
            seen = a if b == depth else b
            col = 0 if seen == a else 1
            for w in sorted({round(p[col], 2) for p in pts}):
                s, e = lo.copy(), hi.copy()
                s[seen] = e[seen] = w
                lines.append([tuple(x) for x in _uv([s, e], direction)])
    else:
        lines += _rect(lo, hi, direction)
        if part["shape"] == "cylinder" and part.get("inner_diameter", 0) > 0:
            k = AXES[part["axis"]]
            center = (lo + hi) / 2
            r = part["inner_diameter"] / 2
            for s in (-1, 1):
                a, b = center.copy(), center.copy()
                a[k], b[k] = lo[k], hi[k]
                off = [i for i in range(3) if i not in (k, depth)][0]
                a[off] += s * r
                b[off] += s * r
                lines.append([tuple(x) for x in _uv([a, b], direction)])
    for c in part.get("cutouts", []):
        a = np.maximum(np.minimum(c["min"], c["max"]), lo)
        b = np.minimum(np.maximum(c["min"], c["max"]), hi)
        if np.all(b - a > 0.01):
            lines += _rect(a, b, direction)
    for h in part.get("holes", []):
        if AXES[h["axis"]] == depth:
            lines += _circle(np.array(h["center"], float), h["diameter"] / 2, direction)
    return lines


def _projector(direction):
    """Projection whose screen axes are the view's (u right, v up): z points from the drawing to the eye."""
    if direction == "iso":  # not a drawing view: only for pictures
        return HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, -1.4, 1), gp_Dir(1.4, 1, 0)))
    (ua, us), _, (da, ds) = VIEWS[direction]
    z = [0.0, 0.0, 0.0]
    z[da] = -ds
    x = [0.0, 0.0, 0.0]
    x[ua] = us
    return HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*z), gp_Dir(*x)))


def _section(shape, direction, cut):
    """The solid behind a section plane, or None when nothing is left."""
    _, _, (k, sign) = VIEWS[direction]
    big = 1e5
    lo, hi = [-big] * 3, [big] * 3
    if sign > 0:
        hi[k] = cut  # remove what lies in front of the plane
    else:
        lo[k] = cut
    tool = BRepPrimAPI_MakeBox(gp_Pnt(*lo), gp_Pnt(*hi)).Shape()
    rest = BRepAlgoAPI_Cut(shape, tool).Shape()
    return rest if volume(rest) > 1e-3 else None


def _polylines(compound):
    out = []
    if compound is None or compound.IsNull():
        return out
    edges = TopExp_Explorer(compound, TopAbs_EDGE)
    while edges.More():
        curve = BRepAdaptor_Curve(TopoDS.Edge_s(edges.Current()))
        a, b = curve.FirstParameter(), curve.LastParameter()
        n = 1 if curve.GetType() == GeomAbs_Line else 48
        pts = [curve.Value(a + (b - a) * i / n) for i in range(n + 1)]
        out.append([(p.X(), p.Y()) for p in pts])
        edges.Next()
    return out


def projected(shapes, direction, cut=None):
    """Edges and outlines of the assembly in one view (u, v in mm), by hidden-line removal over all solids
    together, so a part behind another is hidden. Per solid: [(polyline, visible)], or None if it failed.

    Unlike box outlines this follows the real solids: notches, grooves, slopes, cylinder outlines."""
    if cut is not None:
        shapes = [None if s is None else _section(s, direction, cut) for s in shapes]
    algo = HLRBRep_Algo()
    used = [s for s in shapes if s is not None]
    if not used:
        return [[] for _ in shapes]
    for s in used:
        algo.Add(s)
    algo.Projector(_projector(direction))
    algo.Update()
    algo.Hide()
    h = HLRBRep_HLRToShape(algo)
    out = []
    for s in shapes:
        if s is None:
            out.append([])
            continue
        lines = [(line, True) for c in (h.VCompound(s), h.OutLineVCompound(s)) for line in _polylines(c)]
        lines += [(line, False) for c in (h.HCompound(s), h.OutLineHCompound(s)) for line in _polylines(c)]
        out.append(lines)
    return out


def view_lines(parts, direction, cut=None, shapes=None):
    """(part id, polyline, visible) for every part; projected from the solids when given, else from boxes
    (box outlines count as visible)."""
    per_part = None
    if shapes is not None:
        try:
            per_part = projected(shapes, direction, cut)
        except Exception:  # noqa: BLE001 - fall back to box outlines
            per_part = None
    out = []
    for i, p in enumerate(parts):
        if per_part is not None and shapes[i] is not None:
            out += [(p["id"], line, vis) for line, vis in per_part[i]]
        else:
            out += [(p["id"], line, True) for line in outline(p, direction, cut)]
    return out
