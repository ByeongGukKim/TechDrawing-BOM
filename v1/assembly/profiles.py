"""Construct plate hypotheses from aligned projection lines. Coordinates are mm."""

import re
from collections import Counter
from math import hypot

import cv2
import numpy as np
import pymupdf as fitz

from geometry_core import mask_for, pdfrect


def rect(a, b, c, d):
    return [[a, b], [c, b], [c, d], [a, d]]


def part(key, name, plane, start, length, profile, source, holes=()):
    return {
        "id": key,
        "name": name,
        "plane": plane,
        "start": start,
        "length": length,
        "profile": profile,
        "holes": list(holes),
        "source": source,
    }


def projection(page, config):
    """Largest connected front outline. Ignore independent nearby detail views."""
    if not config.get("scale"):
        return None
    mask, region, zoom = mask_for(config["line_width"])(page, config["roi"])
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    if cv2.contourArea(contour) < 0.04 * mask.size:
        return None
    unit = config["scale"] * 72 / 25.4
    silhouette = np.zeros((h, w), np.uint8)
    cv2.drawContours(silhouette, [contour], 0, 1, -1, offset=(-x, -y))
    return {
        "mask": silhouette,
        "ink": mask[y : y + h, x : x + w].copy(),
        "scale": unit,
        "zoom": zoom,
        "bounds": [
            region.x0 + x / zoom,
            region.y0 + y / zoom,
            region.x0 + (x + w - 1) / zoom,
            region.y0 + (y + h - 1) / zoom,
        ],
    }


def vectors(page, config):
    lines, circles = [], []
    for path in page.get_drawings():
        if abs((path["width"] or 0) - config["line_width"]) > 0.035:
            continue
        r = path["rect"]
        if (
            r.width > 1
            and abs(r.width - r.height) < 0.1
            and len(path["items"]) >= 4
            and all(v[0] == "c" for v in path["items"])
        ):
            circles.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, r.width))
        for item in path["items"]:
            if item[0] == "l":
                lines.append((*item[1], *item[2]))
    return lines, circles


def thru_holes(text, circles, unit):
    """Require an explicit diameter and matching count. Reject concentric rings."""
    counts = Counter()
    for count, diameter in re.findall(
        r"(\d+)\s*[-xX×]\s*[Ø⌀Φ]?\s*(\d+(?:\.\d+)?)\s*(?:HOLE\s*)?THRU\b", text, re.IGNORECASE
    ):
        counts[float(diameter)] += int(count)
    result = []
    for d, n in counts.items():
        found = [
            (x, y)
            for x, y, w in circles
            if abs(w / unit - d) < 0.15 and sum(hypot(x - u, y - v) < 0.1 for u, v, _ in circles) == 1
        ]
        if len(found) == n:
            result.extend((x, y, d) for x, y in found)
    return result


def hole_boxes(page, config):
    if not config.get("scale"):
        return []
    unit = config["scale"] * 72 / 25.4
    roi = pdfrect(page, config["roi"])
    circles = [c for c in vectors(page, config)[1] if roi.contains(fitz.Point(*c[:2]))]
    return [
        fitz.Rect(x - d * unit / 2, y - d * unit / 2, x + d * unit / 2, y + d * unit / 2)
        for x, y, d in thru_holes(page.get_text(), circles, unit)
    ]


def flat_plate(view, thickness, openings):
    """User-selected single plate interpretation of an orthographic outline."""
    s = view["scale"] * view["zoom"]
    contour = max(
        cv2.findContours(view["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
    )
    poly = cv2.approxPolyDP(contour, max(1, 0.15 * s), True).reshape(-1, 2)
    left, _, _, bottom = view["bounds"]
    holes = [
        [
            round(((b.x0 + b.x1) / 2 - left) / view["scale"], 2),
            round((bottom - (b.y0 + b.y1) / 2) / view["scale"], 2),
            round(b.width / view["scale"] / 2, 2),
        ]
        for b in openings
    ]
    profile = [
        [round(float(x) / s, 2), round((view["mask"].shape[0] - 1 - int(y)) / s, 2)] for x, y in poly
    ]
    return [
        part(
            "P1",
            "단일 평판",
            "XY",
            0,
            thickness,
            profile,
            "정면 외곽과 입력 두께 사용 · 내부 홈과 단차는 미반영",
            holes,
        )
    ]


def duct(page, config):
    """L-shaped duct with two sloping faces, side section to right, plan below.

    Reject layouts without the expected correspondences. No project numbers,
    stored meshes, fixed sheet coordinates or fallback product sizes are used.
    """
    text = page.get_text()
    if not config.get("scale") or not all(
        re.search(r"SECTION\s+" + a + r"\s*-\s*" + a, text, re.IGNORECASE) for a in "AB"
    ):
        return []
    lines, circles = vectors(page, config)
    roi = pdfrect(page, config["roi"])
    unit = config["scale"] * 72 / 25.4

    def mm(value):
        # Snap PDF plotting noise to the nearest half mm.
        return round(value / unit * 2) / 2

    horizontal = [(min(x, u), max(x, u), (y + v) / 2) for x, y, u, v in lines if abs(y - v) < 0.08]
    vertical = [(x, min(y, v), max(y, v)) for x, y, u, v in lines if abs(x - u) < 0.08]
    front = [
        (a, b, y)
        for a, b, y in horizontal
        if roi.contains(fitz.Point(a, y))
        and roi.contains(fitz.Point(b, y))
        and b - a > 0.55 * roi.width
    ]
    if len(front) < 3:
        return []
    x0, right, base = max(front, key=lambda p: p[2])
    w = mm(right - x0)
    levels = sorted({mm(base - y) for a, b, y in front if abs(a - x0) < 0.2 and abs(b - right) < 0.2})
    if len(levels) != 3:
        return []
    _, knee, low = levels
    backs = [
        (x, y)
        for x, y, v in vertical
        if x > roi.x1 and abs(v - base) < 0.2 and v - y > 0.55 * roi.height
    ]
    if not backs:
        return []
    back, top = max(backs, key=lambda p: p[0])
    height = mm(base - top)
    side = [
        (mm(base - y), mm(back - x), mm(base - v), mm(back - u))
        for x, y, u, v in lines
        if min(x, u) > back - (base - top) * 0.7
        and max(x, u) <= back + 0.2
        and min(y, v) >= top - 0.2
        and max(y, v) <= base + 0.2
    ]
    # Section coordinates are (height, depth), rear face at depth zero.
    diagonals = [sorted([(a, b), (c, d)]) for a, b, c, d in side if a != c and b != d]
    first = [p for p in diagonals if p[0][0] == 0 and p[1][0] == knee]
    second = [p for p in diagonals if p[0][0] == low and p[1][0] > low]
    if not first or not second:
        return []
    floor, d1 = first[0][0][1], first[0][1][1]
    turn, d2 = max(second, key=lambda p: p[1][1])[1]
    walls = [b for a, b, c, d in side if b == d and b > 0 and abs(a - c) > 0.5 * height]
    if not walls:
        return []
    t = min(walls)
    risers = [
        mm(x - x0)
        for x, y, v in vertical
        if abs(v - (base - low * unit)) < 0.2 and y < base - (low + 2 * t) * unit and x0 < x < right
    ]
    caps = [
        a for a, b, c, d in side if a == c and turn < a < height and min(b, d) == t and max(b, d) > t
    ]
    if not risers or not caps:
        return []
    step, cap = max(risers), max(caps)
    if not (
        0 < t < floor < d1 < d2 and t < knee < low < turn < cap < height and 2 * t < step < w - 2 * t
    ):
        return []
    tabs = [
        mm(x0 - x)
        for x, y, v in vertical
        if roi.x0 < x < x0 and y > base - low * unit - 0.2 and v <= base + 0.2
    ]
    if not tabs:
        return []
    tab = max(tabs)
    holes = [
        [mm(x - x0), mm(base - y), d / 2]
        for x, y, d in thru_holes(text, [c for c in circles if roi.contains(fitz.Point(*c[:2]))], unit)
    ]
    bracket = [
        (mm(min(x, u) - x0), mm(base - min(y, v)))
        for x, y, u, v in lines
        if abs(max(x, u) - (x0 + step * unit)) < 0.2
        and abs(max(y, v) - (base - low * unit)) < 0.2
        and min(x, u) > x0
        and abs(x - u) > t * unit
        and abs(y - v) > t * unit
    ]
    triangle = [h for h in holes if 0 < h[0] < step and h[1] > low]
    if triangle and not bracket:
        return []
    # A-A ring cross sections, aligned with the rear plate.
    plans = [
        (a, b, y)
        for a, b, y in horizontal
        if y > roi.y1 and abs(a - (x0 - tab * unit)) < 0.3 and abs(b - right) < 0.3
    ]
    if not plans:
        return []
    rear = plans[0][2] + t * unit
    rings = []
    for a, b, y in sorted(horizontal):
        if not (x0 < a < b < x0 + step * unit and t < mm(y - rear) < low and 2 * t < mm(b - a) <= low):
            continue
        inner = [
            round((v - u) / unit, 1)
            for u, v, z in horizontal
            if a < u < v < b and abs(u + v - a - b) < 0.3 and rear < z < y
        ]
        if inner:
            rings.append([mm((a + b) / 2 - x0), low / 2, mm(b - a) / 2, max(inner) / 2, mm(y - rear)])
    ports = [
        (mm(x - x0), mm(base - y), mm(d) / 2)
        for x, y, d in circles
        if x0 + step * unit < x < right and top < y < base - turn * unit
    ]
    upper = [
        (mm(x - x0), mm(rear - y), mm(d) / 2)
        for x, y, d in circles
        if x0 + step * unit < x < right and rear - d2 * unit < y < rear
    ]
    if not rings or len(ports) < 2 or not upper:
        return []
    x, y, r = max(ports, key=lambda p: p[2])
    bore = min(rad for px, py, rad in ports if (px, py) == (x, y))
    ux, uz, ur = max(upper, key=lambda p: p[2])
    tower = [abs(b - d) / 2 for a, b, c, d in side if a == c and a > cap and abs((b + d) / 2 - uz) < 1]
    neck = max((b for a, b, c, d in side if b == d and abs((a + c) / 2 - y) < 1), default=0) - d2
    lift = max(
        (a - cap for a, b, c, d in side if a == c and a > cap and abs((b + d) / 2 - uz) < 1), default=0
    )
    if not tower or min(neck, lift, ur, bore) <= 0 or max(tower) <= ur:
        return []
    back_profile = [[-tab, 0], [w, 0], [w, height], [step, height], [step, low], [-tab, low]]
    rear_holes = [h for h in holes if h not in triangle] + [z[:3] for z in rings]
    p = [
        part(
            "01",
            "후면 L자 판",
            "XY",
            0,
            t,
            back_profile,
            "정면 외곽 · 양 끝 돌출부 일체 가정",
            rear_holes,
        ),
        part("02", "전면 하부판", "XY", d1 - t, t, rect(0, knee, w, low), "정면 및 B–B 하부 수직선"),
        part(
            "03",
            "전면 상부판",
            "XY",
            d2 - t,
            t,
            rect(step, turn, w, cap),
            "B–B 상부 수직선 · 개구 추정",
            [[x, y, bore]],
        ),
        part(
            "04",
            "상부 경사판",
            "YZ",
            step,
            w - step,
            [[low, d1 - t], [low, d1], [turn, d2], [turn, d2 - t]],
            "B–B 상부 경사 · 절곡 여부 확인",
        ),
        part(
            "05",
            "하부 경사판",
            "YZ",
            0,
            w,
            [[0, floor], [knee, d1], [knee, d1 - t], [t, floor]],
            "B–B 하부 경사 · 맞댐 추정",
        ),
        part("06", "바닥판", "XZ", 0, t, rect(0, t, w, floor), "B–B 바닥 폭"),
        part(
            "07",
            "수평 덕트 윗판",
            "XZ",
            low - t,
            t,
            rect(0, t, step, d1 - t),
            "정면 및 A–A · 상단 이음 추정",
        ),
    ]
    end = [[t, t], [t, floor], [knee, d1 - t], [low, d1 - t]]
    p.extend(
        [
            part(
                "08",
                "왼쪽 끝판",
                "YZ",
                0,
                t,
                end[:-1] + [[low - t, d1 - t], [low - t, t]],
                "하부 단면 연장 가정",
            ),
            part(
                "09",
                "오른쪽 측판",
                "YZ",
                w - t,
                t,
                end + [[turn, d2 - t], [cap - t, d2 - t], [cap - t, t]],
                "B–B 내측 윤곽",
            ),
            part(
                "10",
                "상승부 안쪽 측판",
                "YZ",
                step,
                t,
                [[low, t], [low, d1 - t], [turn, d2 - t], [cap - t, d2 - t], [cap - t, t]],
                "B–B 내측 윤곽 연장",
            ),
            part(
                "11",
                "상단 마감판",
                "XZ",
                cap - t,
                t,
                rect(step, t, w, d2 - t),
                "B–B 및 상단 개구",
                [[ux, uz, ur]],
            ),
        ]
    )
    if bracket:
        bx, by = bracket[0]
        p.append(
            part(
                "12",
                "삼각 부착판",
                "XY",
                0,
                t,
                [[bx, low], [step, low], [step, by]],
                "정면 삼각부 · 분할 추정",
                triangle,
            )
        )
    for n, (cx, cy, outer, inner, depth) in enumerate(rings, 1):
        p.append(
            part(
                f"A{n}",
                "후면 링",
                "XY",
                -depth,
                depth + t,
                [[cx, cy, outer]],
                "A–A · 중심 높이는 수평부 중앙 가정",
                [[cx, cy, inner]],
            )
        )
    p.extend(
        [
            part(
                "B",
                "전면 연결구",
                "XY",
                d2,
                neck,
                [[x, y, r]],
                "정면 및 B–B · 나사와 단차 생략",
                [[x, y, bore]],
            ),
            part(
                "C",
                "상단 연결구",
                "XZ",
                cap,
                lift,
                [[ux, uz, max(tower)]],
                "A–A 및 B–B · 탭 생략",
                [[ux, uz, ur]],
            ),
        ]
    )
    return p
