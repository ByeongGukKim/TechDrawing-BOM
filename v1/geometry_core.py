"""Shared PDF stroke masks and geometry helpers."""

import collections

import cv2
import numpy as np
import pymupdf as fitz


def pdfrect(page, roi):
    return fitz.Rect(
        roi[0] * page.rect.width,
        roi[1] * page.rect.height,
        roi[2] * page.rect.width,
        roi[3] * page.rect.height,
    )


def ptbox(b, r, s):
    x, y, w, h = b[:4]
    return fitz.Rect(r.x0 + x / s, r.y0 + y / s, r.x0 + (x + w) / s, r.y0 + (y + h) / s)


def widths(page, paths=None):
    return collections.Counter(
        round(float(d["width"]), 3)
        for d in (paths if paths is not None else page.get_drawings())
        if d.get("width") and d.get("color") is not None
    )


def mask_for(width, paths=None):
    def mask(page, roi):
        r = pdfrect(page, roi)
        s = 3
        a = np.zeros((max(1, round(r.height * s)), max(1, round(r.width * s))), np.uint8)
        for d in paths if paths is not None else page.get_drawings():
            if not d.get("width") or d.get("color") is None or abs(d["width"] - width) > 0.035:
                continue
            if not d["rect"].intersects(r) and not r.contains(d["rect"]):
                continue

            def pt(p):
                return round((p.x - r.x0) * s), round((p.y - r.y0) * s)

            for v in d["items"]:
                if v[0] == "l":
                    cv2.line(a, pt(v[1]), pt(v[2]), 255, 1)
                elif v[0] == "re":
                    cv2.rectangle(a, pt(v[1].tl), pt(v[1].br), 255, 1)
                elif v[0] == "qu":
                    cv2.polylines(
                        a,
                        [
                            np.array(
                                [pt(v[1].ul), pt(v[1].ur), pt(v[1].lr), pt(v[1].ll)], dtype=np.int32
                            )
                        ],
                        True,
                        255,
                        1,
                    )
                elif v[0] == "c":
                    q = np.array([pt(z) for z in v[1:]])
                    t = np.linspace(0, 1, 12)[:, None]
                    poly = (
                        (1 - t) ** 3 * q[0]
                        + 3 * (1 - t) ** 2 * t * q[1]
                        + 3 * (1 - t) * t**2 * q[2]
                        + t**3 * q[3]
                    ).astype(np.int32)
                    cv2.polylines(a, [poly], False, 255, 1)
        return a, r, s

    return mask
