"""Material that the drawing shows but the model does not have.

The other checks start from the model and look it up in the drawing, so a forgotten part
passes them all. Here the filled outline of every side, plan and section view is compared
with the silhouette of the finished solids."""

import cv2
import numpy as np
import pymupdf as fitz

from .drawing import SETTINGS

LIMITS = SETTINGS["coverage"]


def _raster(shape, zoom, origin, rings):
    """Fill closed rings, each one on its own so that overlaps stay filled."""
    mask = np.zeros(shape, np.uint8)
    for ring in rings:
        pts = np.rint((np.asarray(ring, float) - origin) * zoom).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def _spots(view, triangles):
    """Bounds of uncovered areas in (along, depth) mm and their share of the view."""
    points = np.concatenate([np.asarray(r, float) for r in view["outline"]])
    low, high = points.min(axis=0) - 3, points.max(axis=0) + 3
    zoom = float(np.clip(7000 / (high - low).max(), 1.5, 8))
    size = tuple(int(v) for v in np.ceil((high - low) * zoom)[::-1] + 1)
    drawn = _raster(size, zoom, low, view["outline"])
    model = _raster(size, zoom, low, triangles)

    def disc(mm):
        n = 2 * max(1, round(mm * zoom)) + 1
        return np.ones((n, n), np.uint8)

    rest = drawn & (1 - cv2.dilate(model, disc(LIMITS["tolerance_mm"])))
    rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, disc(LIMITS["thickness_mm"] / 2))
    _, _, stats, _ = cv2.connectedComponentsWithStats(rest)
    found = []
    for x, y, w, h, area in stats[1:]:
        if area >= LIMITS["area_mm2"] * zoom**2:
            a, b = low + np.array([x, y]) / zoom
            found.append([round(float(v), 1) for v in (a, b, a + w / zoom, b + h / zoom)])
    return found, float(rest.sum() / max(1, drawn.sum()))


def missing(models, profiles, shift=(0, 0, 0), parts=()):
    """One row per view with uncovered areas. Equal areas in repeated sections count once."""
    result = []
    for p in profiles or ():
        k = 0 if p["axis"] == "X" else 1
        flat = [np.reshape(m["verts"], (-1, 3))[:, [k, 2]] + [shift[k], shift[2]] for m in models]
        triangles = [t for v, m in zip(flat, models) for t in v[np.reshape(m["tri"], (-1, 3))]]
        # An opening in an upright part shows as a closed area too, and the model explains it.
        plane = "XZ" if p["axis"] == "X" else "YZ"
        for q in parts:
            for c in q.get("cuts", ()) if q["plane"] == plane else ():
                if len(c["profile"]) > 2:
                    triangles.append(np.add(c["profile"], [shift[k], shift[2]]))
        rows = [(v, *_spots(v, triangles)) for v in p.get("views", ()) if v["outline"]]
        clean = any(share < 0.05 for _, _, share in rows)
        seen = []
        for view, spots, share in rows:
            if clean and share > 0.3:
                # A detail drawing of another part can have the same height by chance.
                continue
            new = [s for s in spots if all(np.abs(np.subtract(s, q)).max() > 2 for q in seen)]
            seen += new
            if new:
                x, dx, y, dy = view["map"]
                boxes = []
                for a, b, c, d in new:
                    u, v = (a, c), (b, d)
                    if p["axis"] == "Y":
                        u, v = v, u
                    boxes.append([*(x + dx * t for t in u), *(y + dy * t for t in v)])
                boxes = [[min(a, b), min(c, d), max(a, b), max(c, d)] for a, b, c, d in boxes]
                result.append(
                    {
                        "axis": p["axis"],
                        "page": view["page"],
                        "rect": view["rect"],
                        "spots": new,
                        "boxes": boxes,
                    }
                )
    return result


def count(rows):
    return sum(len(r["spots"]) for r in rows or ())


def picture(path, row, width=1500):
    """The view as drawn, with a red frame around each uncovered area."""
    with fitz.open(path) as pdf:
        page = pdf[0]
        clip = (fitz.Rect(row["rect"]) + (-14, -14, 14, 14)) & page.rect
        boxes = [fitz.Rect(b) for b in row["boxes"]]
        if max(clip.width, clip.height) > 5 * min(clip.width, clip.height):
            # A long narrow view stays readable when only the relevant part is shown.
            focus = fitz.Rect(boxes[0])
            for b in boxes[1:]:
                focus |= b
            clip &= focus + (-70, -70, 70, 70)
        for b in boxes:
            page.draw_rect(b + (-2, -2, 2, 2), color=(0.85, 0.1, 0.1), width=1.2)
        zoom = min(width / clip.width, 900 / clip.height, 8)
        return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip).tobytes("png")
