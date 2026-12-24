"""Shared connected components and silhouette matching for both PDF pipelines."""

import cv2
import numpy as np


def get_components(a):
    b = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(b, 8)[2]
    boxes = []
    for x, y, w, h, ar in stats[1:]:
        if min(w, h) < 5 or max(w, h) < 14 or ar < 25 or w > a.shape[1] * 0.85 or h > a.shape[0] * 0.9:
            continue
        boxes.append((int(x), int(y), int(w), int(h), int(ar)))
    return [
        q
        for q in boxes
        if not any(
            z[0] <= q[0] + 1
            and z[1] <= q[1] + 1
            and z[0] + z[2] >= q[0] + q[2] - 1
            and z[1] + z[3] >= q[1] + q[3] - 1
            and z[2] * z[3] > q[2] * q[3] * 1.12
            for z in boxes
        )
    ], stats


def iou(a, b):
    x, y, w, h = a[:4]
    X, Y, W, H = b[:4]
    z = max(0, min(x + w, X + W) - max(x, X)) * max(0, min(y + h, Y + H) - max(y, Y))
    return z / max(1, w * h + W * H - z)


def match_inside(a, b, w, h):
    x, y, bw, bh = b[:4]
    x0 = max(0, x - 3)
    y0 = max(0, y - 3)
    img = cv2.dilate(
        a[y0 : min(a.shape[0], y + bh + 3), x0 : min(a.shape[1], x + bw + 3)], np.ones((3, 3), np.uint8)
    )
    out = []
    if w > img.shape[1] or h > img.shape[0] or min(w, h) < 4:
        return out
    template = np.zeros((h, w), np.uint8)
    cv2.rectangle(template, (0, 0), (w - 1, h - 1), 255, 1)
    res = cv2.matchTemplate(img, template, cv2.TM_CCORR_NORMED, mask=template)
    res[~np.isfinite(res)] = 0
    for j in range(5):
        _, v, _, (xx, yy) = cv2.minMaxLoc(res)
        if v < 0.94:
            break
        b1 = (x0 + xx, y0 + yy, w, h)
        if all(iou(b1, B) < 0.3 for B in out):
            out.append(b1)
        res[max(0, yy - 5) : yy + 6, max(0, xx - 5) : xx + 6] = 0
    return out
