"""Bounded solid construction, physical checks and STEP export, all in millimetres."""

import re
from itertools import combinations
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound
from shapely import Point, Polygon, box, orient_polygons


def validate(parts):
    if not isinstance(parts, list) or not 1 <= len(parts) <= 120:
        raise ValueError("부품 후보가 없거나 120개를 초과합니다.")
    ids = set()
    for p in parts:
        key = p["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", key) or key in ids:
            raise ValueError("부품 번호가 올바르지 않거나 중복되었습니다.")
        ids.add(key)
        pts, holes = p["profile"], p["holes"]
        if (
            p["plane"] not in ("XY", "YZ", "XZ")
            or not 0 < len(pts) <= 512
            or len(holes) > 128
            or not isinstance(p["name"], str)
            or not isinstance(p["source"], str)
            or len(p["name"]) > 100
            or len(p["source"]) > 500
        ):
            raise ValueError(f"{key} 형상 형식 오류")
        values = [p["start"], p["length"]] + [x for pt in pts + holes for x in pt]
        if not all(type(x) in (float, int) and isfinite(x) and abs(x) <= 100000 for x in values):
            raise ValueError(f"{key} 좌표 범위 오류")
        circular = len(pts) == 1
        if (
            p["length"] < 0.01
            or len(pts) == 2
            or any(len(v) != 2 for v in ([] if circular else pts))
            or any(len(v) != 3 or v[2] < 0.01 for v in holes + (pts if circular else []))
        ):
            raise ValueError(f"{key} 단면 또는 두께 오류")
        face = Point(pts[0][:2]).buffer(pts[0][2], quad_segs=64) if circular else Polygon(pts)
        if not face.is_valid or face.area < 0.01:
            raise ValueError(f"{key} 외곽선 오류")
        for u, v, r in holes:
            center = Point(u, v)
            if not face.contains(center) or face.boundary.distance(center) <= r:
                raise ValueError(f"{key} 개구가 판 경계를 벗어납니다.")
        for a, b in combinations(holes, 2):
            if np.hypot(a[0] - b[0], a[1] - b[1]) <= a[2] + b[2]:
                raise ValueError(f"{key} 개구가 겹칩니다.")
        cuts = p.get("cuts", [])
        if not isinstance(cuts, list) or len(cuts) > 64:
            raise ValueError(f"{key} 절삭 개수 오류")
        for cut in cuts:
            side, depth = cut["side"], cut["depth"]
            if (
                side not in ("THROUGH", "MIN", "MAX")
                or type(depth) not in (int, float)
                or not isfinite(depth)
            ):
                raise ValueError(f"{key} 절삭 형식 오류")
            if (side == "THROUGH" and depth != 0) or (
                side != "THROUGH" and not 0.01 <= depth < p["length"]
            ):
                raise ValueError(f"{key} 절삭 깊이 오류")
            cutter = dict(p, profile=cut["profile"], holes=[], cuts=[])
            validate([cutter])
            pts = cutter["profile"]
            region = Point(pts[0][:2]).buffer(pts[0][2]) if len(pts) == 1 else Polygon(pts)
            if face.intersection(region).area < 0.001:
                raise ValueError(f"{key} 절삭 위치가 외곽을 벗어납니다.")


def _prism(p):
    plane = p["plane"]

    def point(u, v):
        z = p["start"]
        return gp_Pnt(*{"XY": (u, v, z), "YZ": (z, u, v), "XZ": (u, z, v)}[plane])

    normal = {"XY": (0, 0, 1), "YZ": (1, 0, 0), "XZ": (0, -1, 0)}[plane]

    def circle(u, v, r):
        axis = gp_Ax2(point(u, v), gp_Dir(*normal))
        edge = BRepBuilderAPI_MakeEdge(gp_Circ(axis, r)).Edge()
        return BRepBuilderAPI_MakeWire(edge).Wire()

    if len(p["profile"]) == 1:
        outer = circle(*p["profile"][0])
    else:
        builder = BRepBuilderAPI_MakePolygon()
        for u, v in list(orient_polygons(Polygon(p["profile"])).exterior.coords)[:-1]:
            builder.Add(point(u, v))
        builder.Close()
        outer = builder.Wire()
    face = BRepBuilderAPI_MakeFace(outer)
    for hole in p["holes"]:
        wire = circle(*hole)
        wire.Reverse()
        face.Add(wire)
    direction = gp_Vec(*normal).Multiplied(p["length"] * (-1 if plane == "XZ" else 1))
    shape = BRepPrimAPI_MakePrism(face.Face(), direction).Shape()
    if not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError(f"{p['id']} 솔리드 생성 실패")
    return shape


def solid(p):
    shape = _prism(p)
    for cut in p.get("cuts", []):
        side = cut["side"]
        start = p["start"] - 0.01
        length = cut["depth"] + 0.01
        if side == "THROUGH":
            length = p["length"] + 0.02
        elif side == "MAX":
            start = p["start"] + p["length"] - cut["depth"]
        tool = _prism(dict(p, profile=cut["profile"], start=start, length=length, holes=[]))
        op = BRepAlgoAPI_Cut(shape, tool)
        if not op.IsDone():
            raise ValueError(f"{p['id']} 절삭 계산 실패")
        result = op.Shape()
        solids = TopExp_Explorer(result, TopAbs_SOLID)
        if (
            not solids.More()
            or not BRepCheck_Analyzer(result).IsValid()
            or volume(shape) - volume(result) < 1e-6
        ):
            raise ValueError(f"{p['id']} 절삭 영역이 비었거나 중복됩니다.")
        solids.Next()
        if solids.More():
            raise ValueError(f"{p['id']} 절삭 후 여러 부재로 나뉩니다.")
        shape = result
    return shape


def salvage(parts):
    """Keep every usable part. Remove only the cut or part that cannot become a solid."""

    def usable(p):
        try:
            validate([p])
            solid(p)
            return True
        except (ValueError, RuntimeError):
            return False

    result, notes = [], []
    for p in parts:
        if usable(p):
            result.append(p)
            continue
        kept = dict(p, holes=[], cuts=[])
        if not usable(kept):
            notes.append(f"{p['id']} 형상을 만들지 못해 제외했습니다.")
            continue
        for field in ("holes", "cuts"):
            for item in p.get(field, []):
                trial = dict(kept, **{field: [*kept[field], item]})
                if usable(trial):
                    kept = trial
        lost = sum(len(p.get(f, [])) - len(kept[f]) for f in ("holes", "cuts"))
        notes.append(f"{p['id']} 형상에서 계산할 수 없는 개구·홈 {lost}곳을 생략했습니다.")
        result.append(kept)
    return result, notes


def mesh(shape):
    BRepMesh_IncrementalMesh(shape, 0.15, False, 0.18, False)
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    verts, indices = [], []
    while faces.More():
        face = TopoDS.Face_s(faces.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        offset = len(verts) - 1
        for i in range(1, tri.NbNodes() + 1):
            verts.append(tri.Node(i).Transformed(loc.Transformation()).Coord())
        for i in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(i).Get()
            if face.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            indices.extend((offset + a, offset + b, offset + c))
        faces.Next()
    return np.round(verts, 4), indices


def volume(shape):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return abs(props.Mass())


def _pocket_floor(p):
    """An exact planar contact test avoids repeated Boolean intersections with the tray."""
    cuts = p.get("cuts", [])
    if p["plane"] != "XY" or not cuts or p["holes"] or cuts[0]["side"] != "MAX":
        return None
    if any(len(c["profile"]) < 3 for c in cuts) or any(c["side"] != "THROUGH" for c in cuts[1:]):
        return None
    floor = Polygon(cuts[0]["profile"])
    for opening in cuts[1:]:
        floor = floor.difference(Polygon(opening["profile"]))
    return p["start"] + p["length"] - cuts[0]["depth"], floor


def build(parts):
    validate(parts)
    shapes, models = {}, []
    for p in parts:
        shape = solid(p)
        verts, triangles = mesh(shape)
        shapes[p["id"]] = shape
        models.append(
            {
                "id": p["id"],
                "name": p["name"],
                "note": p["source"],
                "verts": verts.flatten().tolist(),
                "tri": triangles,
                "bounds": [verts.min(axis=0).tolist(), verts.max(axis=0).tolist()],
            }
        )
    clashes, contacts = [], []
    floors = {p["id"]: _pocket_floor(p) for p in parts}
    for a, b in combinations(models, 2):
        left, right = a["id"], b["id"]
        lo, hi = np.array(a["bounds"])
        start, end = np.array(b["bounds"])
        overlap = np.minimum(hi, end) - np.maximum(lo, start)
        if np.any(overlap < -0.05):
            continue
        floor = floors[left]
        if (
            floor
            and abs(start[2] - floor[0]) < 1e-6
            and floor[1].contains_properly(box(*start[:2], *end[:2]))
        ):
            contacts.append([left, right])
            continue
        if np.all(overlap > 0.01):
            op = BRepAlgoAPI_Common(shapes[left], shapes[right])
            if not op.IsDone():
                raise ValueError(f"{left} / {right} 간섭 계산 실패")
            amount = volume(op.Shape())
            if amount > 0.01:
                clashes.append((left, right, round(amount, 2)))
                continue
        if sum(overlap > 0.01) >= 2:
            distance = BRepExtrema_DistShapeShape(shapes[left], shapes[right])
            if distance.IsDone() and distance.Value() < 0.0001:
                contacts.append([left, right])
    return models, contacts, clashes


def compare(models, view):
    """Compare the front outer silhouette at the PDF scale without stretching it."""
    mask = view["mask"]
    h, w = mask.shape
    scale = view["scale"] * view["zoom"]
    points = [np.reshape(m["verts"], (-1, 3))[:, :2] for m in models]
    all_xy = np.vstack(points)
    lo, hi = all_xy.min(axis=0), all_xy.max(axis=0)
    span = (hi - lo) * scale
    factor = min(1, 1000 / max(w, h, *span))
    image = np.zeros(
        (max(1, round(max(h, span[1]) * factor) + 2), max(1, round(max(w, span[0]) * factor) + 2)),
        np.uint8,
    )
    source = np.zeros_like(image)
    orig = cv2.resize(
        mask, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_NEAREST
    )
    source[: orig.shape[0], : orig.shape[1]] = orig
    for m, xy in zip(models, points):
        uv = np.rint((xy - [lo[0], hi[1]]) * [scale * factor, -scale * factor]).astype(np.int32)
        for tri in uv[np.reshape(m["tri"], (-1, 3))]:
            cv2.fillConvexPoly(image, tri, 1)
    contours = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(image, contours, -1, 1, -1)
    score = (source & image).sum() / max(1, (source | image).sum())
    colors = np.array([[250, 252, 255], [245, 148, 56], [32, 161, 155], [65, 94, 149]], np.uint8)
    return round(float(score) * 100, 1), cv2.imencode(".png", colors[source + image * 2][:, :, ::-1])[
        1
    ].tobytes()


def step_bytes(parts, groups):
    validate(parts)
    shapes = {p["id"]: solid(p) for p in parts}
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for ids in groups:
        shape = shapes[ids[0]]
        for key in ids[1:]:
            op = BRepAlgoAPI_Fuse(shape, shapes[key])
            if not op.IsDone() or not BRepCheck_Analyzer(op.Shape()).IsValid():
                raise ValueError("병합을 확인하세요. 유효한 STEP 형상을 만들지 못했습니다.")
            shape = op.Shape()
        solids = TopExp_Explorer(shape, TopAbs_SOLID)
        if not solids.More():
            raise ValueError("STEP 변환 후 솔리드를 찾지 못했습니다.")
        solids.Next()
        if solids.More():
            raise ValueError(f"{'+'.join(ids)} 부재가 하나로 연결되지 않습니다. 병합을 검토하세요.")
        builder.Add(compound, shape)
    writer = STEPControl_Writer()
    if writer.Transfer(compound, STEPControl_AsIs) != IFSelect_RetDone:
        raise ValueError("STEP 변환 실패")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "assembly.step"
        if writer.Write(str(path)) != IFSelect_RetDone:
            raise ValueError("STEP 저장 실패")
        return path.read_bytes()
