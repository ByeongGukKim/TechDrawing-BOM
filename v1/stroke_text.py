"""Read text that a CAD converter saved as plain strokes.

Every glyph is compared with sample shapes of the same stroke font. Only clear matches are
used, and dimension values are trusted later only when several of them agree on one scale."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

FONT = Path(__file__).with_name("stroke_font.json")
SIZE = 28


def _clusters(paths, limit):
    """Touching strokes of at most one letter size, as lists of segments."""
    small = []
    for p in paths:
        r = p["rect"]
        if max(r.width, r.height) > limit or any(i[0] != "l" for i in p["items"]):
            continue
        small.append([(*i[1], *i[2]) for i in p["items"]])
    owner = list(range(len(small)))

    def root(k):
        while owner[k] != k:
            owner[k] = owner[owner[k]]
            k = owner[k]
        return k

    cells = defaultdict(list)
    for k, segments in enumerate(small):
        for a, b, c, d in segments:
            for t in np.linspace(0, 1, max(2, int(np.hypot(c - a, d - b) / 0.4) + 1)):
                x, y = a + t * (c - a), b + t * (d - b)
                cells[round(x / 0.36), round(y / 0.36)].append(k)
    for (x, y), members in cells.items():
        near = members + cells.get((x + 1, y), []) + cells.get((x, y + 1), [])
        for k in near:
            owner[root(k)] = root(members[0])
    groups = defaultdict(list)
    for k, segments in enumerate(small):
        groups[root(k)] += segments
    result = []
    for segments in groups.values():
        a = np.array(segments)
        box = [a[:, ::2].min(), a[:, 1::2].min(), a[:, ::2].max(), a[:, 1::2].max()]
        if max(box[2] - box[0], box[3] - box[1]) <= limit:
            result.append((box, a))
    return result


def _lines(glyphs):
    """Chain glyphs from left to right while they share one row."""
    glyphs = sorted(glyphs, key=lambda g: g[0][0])
    lines = []
    for box, segments in glyphs:
        height = box[3] - box[1]
        best = None
        for line in lines:
            top, bottom, right, tall = line["band"]
            size = max(tall, height)
            same = height < 0.6 * tall or tall < 0.6 * height or abs(bottom - box[3]) < 0.25 * size
            middle = (box[1] + box[3]) / 2
            if (
                same
                and -0.3 * size < box[0] - right < 1.1 * size
                and (top - 0.3 * size < middle < bottom + 0.3 * size)
            ):
                best = line if best is None or right > best["band"][2] else best
        if best is None:
            lines.append({"band": [box[1], box[3], box[2], height], "glyphs": [(box, segments)]})
            continue
        top, bottom, right, tall = best["band"]
        if height > 0.6 * tall:
            top, bottom = (
                (min(top, box[1]), max(bottom, box[3])) if tall > 0.6 * height else (box[1], box[3])
            )
        best["band"] = [top, bottom, max(right, box[2]), bottom - top]
        last = best["glyphs"][-1]
        overlap = min(last[0][2], box[2]) - max(last[0][0], box[0])
        if overlap > 0.5 * min(last[0][2] - last[0][0], box[2] - box[0]) and overlap >= 0:
            joined = [*map(min, last[0][:2], box[:2]), *map(max, last[0][2:], box[2:])]
            best["glyphs"][-1] = joined, np.vstack([last[1], segments])
        else:
            best["glyphs"].append((box, segments))
    return lines


def _raster(segments, left, top, height):
    image = np.zeros((SIZE + 12, SIZE + 12), np.uint8)
    points = (segments.reshape(-1, 2) - [left, top]) * SIZE / height + 6
    for a, b in np.rint(points.reshape(-1, 2, 2) * 8).astype(np.int32):
        cv2.line(image, tuple(map(int, a)), tuple(map(int, b)), 255, 3, cv2.LINE_AA, 3)
    image = cv2.GaussianBlur(image, (0, 0), 1.6).astype(np.float32)
    return image / max(1e-6, float(np.linalg.norm(image)))


def samples():
    font = json.loads(FONT.read_text(encoding="utf8"))
    return [(c, _raster(np.array(s, float), 0, 0, 1)) for c, shapes in font.items() for s in shapes]


def _turn(paths_glyphs):
    """Text that runs upwards is read after a quarter turn."""
    result = []
    for (a, b, c, d), s in paths_glyphs:
        t = np.column_stack([-s[:, 1], s[:, 0], -s[:, 3], s[:, 2]])
        result.append(([-d, a, -b, c], t))
    return result


def read(paths, limit=9):
    """Return rows of (text, box, vertical) for readable words."""
    known = samples()
    glyphs = _clusters(paths, limit)
    rows = []
    for vertical in (False, True):
        for line in _lines(_turn(glyphs) if vertical else glyphs):
            top, bottom, _, height = line["band"]
            if height < 1.5:
                continue
            word, broken = [], False
            for box, segments in [*line["glyphs"], (None, None)]:
                found = None
                if box:
                    image = _raster(segments, box[0], top, height)
                    scores = defaultdict(float)
                    for c, sample in known:
                        scores[c] = max(scores[c], float((image * sample).sum()))
                    order = sorted(scores, key=scores.get, reverse=True)
                    if scores[order[0]] > 0.8 and scores[order[0]] - scores[order[1]] > 0.015:
                        found = order[0], scores[order[0]], box
                if word and (box is None or box[0] - word[-1][2][2] > 0.75 * height):
                    b = [word[0][2][0], top, word[-1][2][2], bottom]
                    if vertical:
                        b = [b[1], -b[2], b[3], -b[0]]
                    if not broken:
                        text = "".join(w[0] for w in word)
                        rows.append((text, b, vertical, min(w[1] for w in word)))
                    word, broken = [], False
                if box:
                    # One unreadable letter makes the whole word unusable.
                    broken = broken or not found
                    word.append(found or ("", 0, box))
    return rows
