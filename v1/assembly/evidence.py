"""Reuse the PDF's text layer and primary-view placements. PDF positions are in points."""

import re
from collections import defaultdict
from math import hypot

import pymupdf as fitz


def annotations(page):
    lines = []
    for block in page.get_text("dict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            lines.append((text, fitz.Rect(line["bbox"])))
    details = []
    for text, r in lines:
        m = re.fullmatch(r"DETAIL\s*([A-Z]\d?|\d+)?", text, re.IGNORECASE)
        if not m:
            continue
        code = m[1] or next(
            (
                s
                for s, b in lines
                if re.fullmatch(r"[A-Z]\d?|\d+", s) and abs(b.x0 - r.x1) < 5 and abs(b.y1 - r.y1) < 5
            ),
            "",
        )
        if code:
            details.append([code, round(r.x0), round(r.y0)])
    welds = []
    for text, r in lines:
        if not re.search(r"용접|\bWELD(?:ING|ED)?\b", text, re.IGNORECASE):
            continue
        general = bool(re.match(r"^\d+\s*[.)]|^NOTE", text, re.IGNORECASE))
        around = [
            s
            for s, b in lines
            if re.search(r"\bTAP\b|\bTHRU\b", s, re.IGNORECASE)
            and abs(b.x0 - r.x0) < 40
            and b.y0 < r.y0
            and -0.35 * r.height < r.y0 - b.y1 < 12
        ]
        x, y = round(r.x0), round(r.y0)
        label = ""
        if not general and details:
            nearby = [
                entry
                for entry in details
                if abs(entry[1] - x) < page.rect.width * 0.34
                and -page.rect.height * 0.04 < entry[2] - y < page.rect.height * 0.32
            ]
            # A leader beside its detail is normally above the caption. A note
            # below the caption, on the other hand, is often centred under it.
            if around:
                nearby = [entry for entry in nearby if entry[2] >= y - 8] or nearby
            if text.upper() == "WELDING":
                nearby = [entry for entry in nearby if entry[1] < x] or nearby
            if nearby:
                label = min(nearby, key=lambda t: hypot(t[1] - x, t[2] - y))[0]
        welds.append(
            {"text": text[:160], "at": [x, y], "detail": label, "near": around[:2], "general": general}
        )
    return {
        "welds": welds,
        "details": details,
        "size": [round(page.rect.width), round(page.rect.height)],
    }


def collect(data, code, config, marks):
    """Keep the measured sizes separate from scaled bounding boxes and actual quantities."""
    by_label = defaultdict(list)
    for c, label, ref, p, *row in data["placements"]:
        if c == code and p == config.get("primary", p):
            by_label[label].append([ref, *[round(v, 2) for v in row[:4]]])
    result = []
    for row in data["rows"]:
        if row[0] != code or not by_label[row[2]]:
            continue
        label = row[2]
        m = marks.get((code, label))
        result.append(
            {
                "label": label,
                "kind": row[3],
                "qty": row[5],
                "boxes": by_label[label],
                "marked": m[3:5] if m else [],
                "machining": m[7] if m and len(m) > 7 else "",
                "origin": m[5] if m else "",
            }
        )
    return result


def compact(groups):
    """Each label appears once. Centres are in PDF points, ordered by location ID."""
    result = []
    for g in groups:
        boxes = g["boxes"]
        centers = [[round((a + c) / 2, 1), round((b + d) / 2, 1)] for _, a, b, c, d in boxes]
        result.append(
            [
                g["label"],
                g["kind"],
                g["qty"],
                len(boxes),
                g["marked"],
                g["machining"],
                g["origin"],
                centers,
            ]
        )
    return result


def crops(page, info, max_count=4):
    """Prioritize local weld callouts, then unrepresented detail captions."""
    w, h = info["size"]
    targets = []
    for weld in info["welds"]:
        if weld["general"]:
            continue
        x, y = weld["at"]
        if weld["near"]:
            region = (x - 0.13 * w, y - 0.11 * h, x + 0.15 * w, y + 0.11 * h)
        else:
            region = (x - 0.14 * w, y - 0.235 * h, x + 0.14 * w, y + 0.034 * h)
        targets.append([weld["detail"] or "WELD", region])
    for code, x, y in sorted(info["details"], key=lambda e: (e[0] in ("A", "B"), e[0])):
        if code not in [v[0] for v in targets]:
            targets.append([code, (x - 0.13 * w, y - 0.235 * h, x + 0.13 * w, y + 0.035 * h)])
    for label, box in targets[:max_count]:
        r = fitz.Rect(box) & page.rect
        if r.is_empty:
            continue
        z = min(3.5, 800 / max(r.width, r.height))
        yield (
            [label, [round(v) for v in r]],
            page.get_pixmap(matrix=fitz.Matrix(z, z), clip=r, alpha=False).tobytes("png"),
        )
