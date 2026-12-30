"""Hole notes of a drawing and the circle each one points at.

A hole note ("18-M6 TAP DP12.5") stands on a line whose leader ends in an arrow on the hole's circle.
"""

import re

import numpy as np

ARROW = 5.669  # pt: an arrowhead is 2 mm long and is not part of the leader line
PIPE = re.compile(r"(N?PT)\s*(\d+(?:\s+\d+)?(?:\s*/\s*\d+)?)|(\d+(?:\s*/\s*\d+)?)\s*[\"”″]\s*(N?PT)?\s*TAP", re.I)
METRIC = re.compile(r"(?<![\w.])M\s*(\d+(?:\.\d+)?)(?:\s*[xX×]\s*P?\s*[\d.]+)?|(?<![\d./])(\d+(?:\.\d+)?)\s*TAP", re.I)
THREAD_WORD = re.compile(r"TAP|M\s*\d+(?:\.\d+)?\s*[xX×]\s*P", re.I)
DEPTH = re.compile(r"DP\s*(\d+(?:\.\d+)?)|(THRU)", re.I)
PLAIN = re.compile(r"^[^\w+-]*(?:\d+\s*[-xX×]\s*)*[^\w+-]*(\d+(?:\.\d+)?)\s*(?:HOLE\s*)?(?:THRU|DP)", re.I)


def pipe_size(text):
    """'1/8' for 'PT 1/8"', 'PT1/8' or '1/8" NPT TAP', else None."""
    m = PIPE.search(str(text or ""))
    if not m:
        return None
    return (m.group(2) or m.group(3)).replace(" ", "")


def read_note(text):
    """{thread: 'M6' | 'PT1/8' | '', diameter, depth (0 = through, None = unsaid)}, or None if not a hole note."""
    how = DEPTH.search(text)
    depth = None if not how else float(how.group(1)) if how.group(1) else 0.0
    pipe = pipe_size(text)
    if pipe:
        return {"thread": "PT" + pipe, "diameter": None, "depth": depth}
    if THREAD_WORD.search(text):
        m = METRIC.search(text)
        size = m and (m.group(1) or m.group(2))
        return {"thread": f"M{float(size):g}", "diameter": None, "depth": depth} if size else None
    if not how:
        return None
    m = PLAIN.match(text)
    return {"thread": "", "diameter": float(m.group(1)) if m else None, "depth": depth}


def _leaders(seg, box):
    """(y of the underline, [(end, direction)]) of the leader lines that start at a text's underline."""
    x0, _, x1, y1 = box
    lo, hi = np.minimum(seg[:, 0], seg[:, 2]), np.maximum(seg[:, 0], seg[:, 2])
    under = np.flatnonzero((np.abs(seg[:, 3] - seg[:, 1]) < 0.2) & (hi - lo > 5) & (seg[:, 1] > y1 - 1)
                           & (seg[:, 1] < y1 + 3) & (np.minimum(hi, x1) - np.maximum(lo, x0) > 0.5 * (x1 - x0)))
    out = []
    for i in under[:4]:
        for start in (seg[i, :2], seg[i, 2:4]):
            p, last, done = start, None, {int(i)}
            for _ in range(6):  # a leader has a bend or two
                a = np.hypot(*(seg[:, :2] - p).T) < 0.15
                b = np.hypot(*(seg[:, 2:4] - p).T) < 0.15
                near = [j for j in np.flatnonzero(a | b).tolist() if j not in done and abs(seg[j, 4] - seg[i, 4]) < 0.05]
                if not near:
                    break
                j = near[0]
                done.add(j)
                p, last = (seg[j, 2:4] if a[j] else seg[j, :2]), p
            if last is not None and np.hypot(*(p - last)) > 1e-6:
                out.append((np.array(p), (p - last) / np.hypot(*(p - last))))
    return (float(seg[under[0], 1]) if len(under) else None), out


def _pointed(circles, end, way):
    """The circle a leader's arrow touches, or None. An arrow of a hole note also aims at the centre."""
    if not len(circles):
        return None
    tip = end + ARROW * way
    off = np.abs(np.hypot(circles[:, 0] - tip[0], circles[:, 1] - tip[1]) - circles[:, 2])
    aside = np.abs((circles[:, 0] - tip[0]) * way[1] - (circles[:, 1] - tip[1]) * way[0])
    ok = (off < 0.12) & (aside < 0.1 + 0.05 * circles[:, 2])
    if not ok.any():
        ok = (off < 0.05) & (circles[:, 5] >= 100)
    if not ok.any():  # a dot instead of an arrow sits on the circle itself
        off = np.abs(np.hypot(circles[:, 0] - end[0], circles[:, 1] - end[1]) - circles[:, 2])
        ok = (off < 1.0) & (circles[:, 5] >= 100) & (circles[:, 5] < 340)
    pick = np.flatnonzero(ok)
    return circles[pick[np.argmin(off[pick])]] if len(pick) else None


def pointed_notes(pages):
    """[{page, text, note, circle or None, tip}] for every hole note."""
    out = []
    for k, page in enumerate(pages, 1):
        seg, circles = page.get("segments"), page.get("circles")
        if seg is None or not len(seg):
            continue
        circles = np.zeros((0, 6)) if circles is None else circles
        seg = seg[(seg[:, 4] < page.get("pen", 0) - 0.05) & (seg[:, 5] == 0) & (seg[:, 6] == 0)]  # thin solid lines
        lines = []  # (underline y, x range, circle, tip) of notes with a leader: a second line of text shares it
        rest = []
        for t in page.get("texts", []):
            note = read_note(t["text"])
            if note is None:
                continue
            y, ends = _leaders(seg, t["box"])
            entry = {"page": k, "text": t["text"], "note": note, "circle": None, "tip": None}
            out.append(entry)
            for end, way in ends:
                entry["tip"] = end + ARROW * way
                entry["circle"] = _pointed(circles, end, way)
                if entry["circle"] is not None:
                    break
            (lines if y is not None else rest).append((y, t["box"], entry))
        for _, box, entry in rest:
            for y, above, first in lines:
                if -1 < box[1] - y < 6 and min(box[2], above[2]) > max(box[0], above[0]):
                    entry["circle"], entry["tip"] = first["circle"], first["tip"]
    return out
