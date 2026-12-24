"""Identical pre-weld parts and the drawing excerpt that represents each of them.

Two parts are the same when one can be turned in 90 degree steps onto the other: equal
size, equal edges and equal small holes. Mirror images are different parts. Small holes are
not modelled as solids, so they are compared from the front view."""

import re
from collections import Counter
from io import BytesIO
from itertools import permutations, product

import numpy as np
import pymupdf as fitz
from PIL import Image, ImageFilter

from .drawing import SETTINGS

TURNS = [
    turn
    for order in permutations(range(3))
    for signs in product((1, -1), repeat=3)
    for turn in [np.eye(3)[list(order)] * np.reshape(signs, (3, 1))]
    if np.linalg.det(turn) > 0
]


def feature_edges(xyz, triangles):
    """Match coincident edges in 3D before front and rear surfaces overlap in projection."""
    lines = {}
    for tri in np.reshape(triangles, (-1, 3)):
        a, b, c = xyz[tri]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal /= length
        for j, k in zip(tri, np.roll(tri, 1)):
            edge = tuple(sorted((tuple(xyz[j]), tuple(xyz[k]))))
            lines.setdefault(edge, ((j, k), []))[1].append(normal)
    for indices, normals in lines.values():
        if len(normals) != 2 or np.dot(*normals) < 0.96:
            yield indices


class Outline:
    """Edges and holes of one part around the middle of its bounding box."""

    def __init__(self, model):
        low, high = np.array(model["bounds"])
        self.size, self.middle, self.model = high - low, (low + high) / 2, model
        self.holes = np.reshape(model.get("marks") or [], (-1, 3)) - [*self.middle[:2], 0]
        self._edges = None

    def edges(self):
        if self._edges is None:
            xyz = np.reshape(self.model["verts"], (-1, 3))
            pairs = np.array(list(feature_edges(xyz, self.model["tri"])), int).reshape(-1, 2)
            self._edges = (xyz - self.middle)[pairs]
        return self._edges


def _samples(edges, step):
    start, end = edges[:, 0], edges[:, 1]
    count = np.ceil(np.linalg.norm(end - start, axis=1) / step).astype(int).clip(1, 200)
    row = np.repeat(np.arange(len(edges)), count)
    t = (np.concatenate([np.arange(n) for n in count]) + 0.5) / count[row]
    return start[row] + (end - start)[row] * t[:, None]


def _near(points, edges, limit):
    """Every point lies on some edge."""
    start, along = edges[:, 0], edges[:, 1] - edges[:, 0]
    square = np.maximum((along**2).sum(axis=1), 1e-12)
    for chunk in np.array_split(points, len(points) // 250 + 1):
        offset = chunk[:, None] - start
        t = ((offset * along).sum(axis=2) / square).clip(0, 1)
        if (((offset - t[:, :, None] * along) ** 2).sum(axis=2).min(axis=1) > limit**2).any():
            return False
    return True


def _same_holes(a, b, limit):
    left = list(b)
    for x, y, r in a:
        match = next(
            (
                i
                for i, q in enumerate(left)
                if np.hypot(q[0] - x, q[1] - y) < 2 * limit and abs(q[2] - r) < limit
            ),
            None,
        )
        if match is None:
            return False
        left.pop(match)
    return not left


def same(a, b, limit=None):
    limit = limit or SETTINGS["same_part_mm"]
    if len(a.holes) != len(b.holes) or np.abs(np.sort(a.size) - np.sort(b.size)).max() > limit:
        return False
    for turn in TURNS:
        if np.abs(np.abs(turn) @ a.size - b.size).max() > limit:
            continue
        if len(a.holes):
            # A hole seen on the front may be blind, so the part may not be turned over.
            if turn[2, 2] < 0.5:
                continue
            moved = np.column_stack([a.holes[:, :2] @ turn[:2, :2].T, a.holes[:, 2]])
            if not _same_holes(moved, b.holes, limit):
                continue
        left, right = a.edges() @ turn.T, b.edges()
        if not len(left) or not len(right):
            continue
        step = max(1.0, np.linalg.norm(a.size) / 150)
        if _near(_samples(left, step), right, 2 * limit) and _near(
            _samples(right, step), left, 2 * limit
        ):
            return True
    return False


def classify(models):
    """Number the identical parts. Returns the member indices of each kind."""
    kinds = []
    for index, model in enumerate(models):
        outline = Outline(model)
        for first, members in kinds:
            if same(first, outline):
                members.append(index)
                break
        else:
            kinds.append((outline, [index]))
    return [members for _, members in kinds]


def codes(models, kinds):
    """Reuse the 2D letter. A letter covering several different parts gets (1), (2) ..."""
    names = []
    for members in kinds:
        first = models[members[0]]
        labels = [models[i].get("label") or "" for i in members]
        plain = [re.sub(r"-\d+$", "", v) for v in labels]
        known = [v for v in dict.fromkeys(plain) if v and not re.fullmatch(r"N\d+", v)]
        if first["id"] == "BASE" or "+" in first["id"] or not any(labels):
            names.append(first["id"])
        else:
            names.append("·".join(known) or plain[0])
    total, seen = Counter(names), Counter()
    result = []
    for name in names:
        seen[name] += 1
        result.append(name if total[name] == 1 else f"{name}({seen[name]})")
    return result


def excerpts(models, view, aligned, files):
    """Choose one drawing area per kind: {kind: (path, clip)}.

    The 2D excerpt is used when it shows a member of the kind. Otherwise the same area is cut
    from the front view at the position of the first member."""
    result = {}
    corners = np.array([m["bounds"] for m in models])
    left, top = corners[:, 0, 0].min(), corners[:, 1, 1].max()
    for m in models:
        kind = m["kind"]
        path = files.get(m.get("ref"))
        if path and path.is_file() and result.get(kind, (None, True))[1]:
            result[kind] = path, None
        elif kind not in result and aligned:
            (a, b, _), (c, d, _) = m["bounds"]
            x, y = view["bounds"][:2]
            unit = view["scale"]
            clip = (x + (a - left) * unit, y + (top - d) * unit)
            clip += (x + (c - left) * unit, y + (top - b) * unit)
            result[kind] = None, tuple(round(v + p, 2) for v, p in zip(clip, (-5, -5, 5, 5)))
    return result


def render(path, clip=None, frame=(840, 280)):
    """The whole excerpt on a white frame with the shape of a table cell.

    Strokes are widened a little, because the table shows the image at a third of its size."""
    with fitz.open(path) as pdf:
        page = pdf[0]
        area = (fitz.Rect(clip) if clip else page.rect) & page.rect
        if area.is_empty:
            return None
        zoom = 2 * min(frame[0] / area.width, frame[1] / area.height)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=area, alpha=False)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).filter(
        ImageFilter.MinFilter(5)
    )
    image.thumbnail(frame, Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", frame, "white")
    sheet.paste(image, ((frame[0] - image.width) // 2, (frame[1] - image.height) // 2))
    buffer = BytesIO()
    sheet.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def ranges(ids):
    """D01, D02, D03, D07 becomes D01~D03, D07."""
    runs = []
    for key in sorted(ids):
        found = re.fullmatch(r"(.*?)(\d+)", key)
        head, number = (found[1], int(found[2])) if found else (key, None)
        if runs and number is not None and runs[-1][0] == head and runs[-1][1] == number - 1:
            runs[-1][1:] = [number, runs[-1][2], key]
        else:
            runs.append([head, number, key, key])
    return ", ".join(a if a == b else f"{a}~{b}" for _, _, a, b in runs)
