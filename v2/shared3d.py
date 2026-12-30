"""Where a shared part is used: every product that has it, and the places where it is attached.

Built from the saved analyses and the parts library; no AI is called and no file is written.
"""

import base64
import itertools
import json
import re
from pathlib import Path

import numpy as np

import library
import model3d
import ui

ROOT = Path(__file__).parent


def product(code, run):
    """Meshes and edges of one analysed drawing: 0.1 mm integers around its middle, one record per part."""
    folder = library.OUTPUT / run / code.split(" ")[-1]
    best = json.loads((folder / "result.json").read_text(encoding="utf8"))["best_round"]
    parts = json.loads((folder / f"model_round{best}.json").read_text(encoding="utf8"))["parts"]
    built, verts, tris, lines, rows = {}, [], [], [], []
    nv = nt = ne = 0
    for p in map(model3d.normalize, parts):
        at = np.array(p["position"], float)
        key = _moved(p, at)
        if key not in built:  # repeated blocks are built once
            shape = model3d.solid(json.loads(key))
            v, t = model3d.mesh(shape)
            built[key] = (np.asarray(v, float).reshape(-1, 3), np.asarray(t, int), model3d.edges(shape))
        v, t, e = built[key]
        if not len(v):
            continue
        rows.append([p["id"], nt, len(t), ne, len(e), v.min(axis=0) + at, v.max(axis=0) + at, p.get("name", "")])
        verts.append(v + at)
        tris.append(t + nv)
        lines.append(e + at)
        nv, nt, ne = nv + len(v), nt + len(t), ne + len(e)
    verts, lines = np.concatenate(verts), np.concatenate(lines)
    middle = (verts.min(axis=0) + verts.max(axis=0)) / 2
    for r in rows:
        r[5], r[6] = r[5] - middle, r[6] - middle
    verts, tris = verts - middle, np.concatenate(tris)
    return {"code": code, "verts": verts, "tris": tris, "lines": lines - middle, "parts": rows,
            "on": attached(verts, tris, rows)}


def _inside(points, corners, axis):
    """Which points lie inside a closed mesh: a ray along `axis` leaves it an odd number of times.
    `corners` holds the three corners of every triangle."""
    a, b = model3d.across("XYZ"[axis])
    low, high = corners[..., [a, b]].min(axis=1), corners[..., [a, b]].max(axis=1)
    corners = corners[np.all((low < points[:, [a, b]].max(axis=0)) & (high > points[:, [a, b]].min(axis=0)), axis=1)]
    p, q = points[:, None, [a, b]], corners[None][..., [a, b]]
    # twice the signed areas of the three triangles that the point makes with the sides
    side = [(q[:, :, i, 0] - p[..., 0]) * (q[:, :, j, 1] - p[..., 1]) - (q[:, :, j, 0] - p[..., 0]) * (q[:, :, i, 1] - p[..., 1])
            for i, j in ((1, 2), (2, 0), (0, 1))]
    total = side[0] + side[1] + side[2]
    hit = np.all([d > 0 for d in side], axis=0) | np.all([d < 0 for d in side], axis=0)
    height = sum(d * corners[None, :, k, axis] for k, d in enumerate(side)) / np.where(hit, total, 1)
    return (hit & (height > points[:, None, axis])).sum(axis=1) % 2 == 1


def _spread(start, end):
    """Points along a stretch and the length each stands for: seven even ones, and more near the ends, where a
    narrow rim would be missed. Slightly off round numbers, so that no ray runs along an edge."""
    length = end - start
    at = np.concatenate([(np.arange(7) + 0.4871) / 7 * length, *([d, length - d] for d in (2.013, 6.037) if 2 * d < length)])
    at = np.unique(at)
    limits = np.concatenate([[0], (at[1:] + at[:-1]) / 2, [length]])
    return start + at, np.diff(limits)


def attached(verts, tris, rows, gap=0.6):
    """For every part the index of the part it is attached to, or -1: the largest flat contact with a part
    that is not smaller. Boxes that touch are only candidates; a grid of points shows real contact, so a plate
    that is cut away at that place does not count."""
    if not rows:
        return []
    lo, hi = np.array([r[5] for r in rows], float), np.array([r[6] for r in rows], float)
    volume = np.prod(hi - lo, axis=1)
    corners = [verts[tris[r[1]:r[1] + r[2]]].reshape(-1, 3, 3) for r in rows]
    out = []
    for i in range(len(rows)):
        best = (0.0, -1)
        for axis in range(3):
            a, b = [k for k in range(3) if k != axis]
            start, end = np.maximum(lo[i], lo), np.minimum(hi[i], hi)
            area = np.clip(end[:, a] - start[:, a], 0, None) * np.clip(end[:, b] - start[:, b], 0, None)
            for sign, face, other in ((-1, lo[i, axis], hi[:, axis]), (1, hi[i, axis], lo[:, axis])):
                near = (np.abs(other - face) <= gap) & (volume >= volume[i] * 0.999) & (np.arange(len(rows)) != i)
                for j in np.flatnonzero(near & (area > best[0])):
                    (p, wide), (q, deep) = _spread(start[j, a], end[j, a]), _spread(start[j, b], end[j, b])
                    points = np.empty((len(p) * len(q), 3))
                    points[:, a], points[:, b] = np.repeat(p, len(q)), np.tile(q + 0.0043, len(p))
                    mine, theirs = points.copy(), points
                    mine[:, axis], theirs[:, axis] = face - sign * 0.3, other[j] + sign * 0.3
                    both = _inside(mine, corners[i], axis) & _inside(theirs, corners[j], axis)
                    real = np.outer(wide, deep).ravel() @ both
                    if real > best[0]:
                        best = (real, int(j))
        out.append(best[1])
    return out


def _moved(part, at):
    """The part as if it stood at the origin, as text: equal text means equal shape."""
    a, b = model3d.across(part["axis"])
    shift = lambda q: np.round(np.subtract(q, at), 3).tolist()
    return json.dumps({
        **{k: part[k] for k in ("shape", "axis", "size", "inner_diameter")}, "position": [0.0, 0.0, 0.0],
        "profile": np.round(np.subtract(part["profile"], at[[a, b]]), 3).tolist() if part["profile"] else [],
        "cutouts": [{"min": shift(c["min"]), "max": shift(c["max"])} for c in part.get("cutouts", [])],
        "holes": [{**{k: h.get(k) for k in ("axis", "diameter", "depth")}, "center": shift(h["center"])}
                  for h in part.get("holes", [])]}, sort_keys=True)


def users(entries):
    """The drawings that have at least one part in common with another drawing, in order."""
    return sorted({c for e in entries if len(e["drawings"]) > 1 for c in e["drawings"]})


def turns():
    """The 24 ways to set a box on a table (no mirror images)."""
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            r = np.zeros((3, 3))
            r[range(3), order] = signs
            if np.linalg.det(r) > 0:
                yield r


def best_turn(centres, reference):
    """The turn that brings shared parts closest to their places in the reference product. The AI is free to
    choose which way a product lies, so the same product may be saved lying down or standing up."""
    ids = [i for i in centres if i in reference]
    if not ids:
        return np.eye(3)

    def cost(r):
        return np.mean(np.concatenate([
            np.linalg.norm((centres[i] @ r.T)[:, None] - reference[i][None], axis=2).min(axis=1) for i in ids]))
    options = [np.eye(3), *turns()]  # as saved, unless another turn is really better
    return options[int(np.argmin([cost(r) - (0.5 if k == 0 else 0) for k, r in enumerate(options)]))]


def size_key(spec, material):
    """Equal for parts of the same outer size and material, whatever their holes or outline."""
    plain = re.sub(r"\(.*?\)", "", spec)
    return f"{material}|{'Ø' if 'Ø' in plain else ''}|{sorted(float(n) for n in re.findall(r'[0-9.]+', plain))}"


def _lay(products, places):
    """One turn per product. Products that share parts, directly or through others, are laid like the flattest of
    them, so the same place can be compared from the same side."""
    out, left = {}, list(range(len(products)))
    while left:
        pairs = [(k, m) for k in left for m in out if places[k].keys() & places[m].keys()]
        if pairs:
            k, m = max(pairs, key=lambda c: len(places[c[0]].keys() & places[c[1]].keys()))
            out[k] = best_turn(places[k], {i: c @ out[m].T for i, c in places[m].items()})
        else:  # nothing in common with those already laid
            k = min(left, key=lambda k: np.ptp(products[k]["verts"][:, 2]))
            out[k] = np.eye(3)
        left.remove(k)
    return [out[k] for k in range(len(products))]


def page(products, entries, drawings):
    """The viewer as one HTML text. `products` = results of product() for the drawings of users()."""
    about = {d["code"]: d for d in drawings}
    data, used, placing = [], set(), []
    for q in products:
        of = {m: r["부품 ID"] for r in library.bom(q["code"]) for m in r["구성 id"].split(", ")}
        kept = [k for k, r in enumerate(q["parts"]) if r[0] in of]
        index = {k: n for n, k in enumerate(kept)}
        rows = [(of[q["parts"][k][0]], *q["parts"][k][1:], index.get(q["on"][k], -1)) for k in kept]
        centres = {}
        for r in rows:
            centres.setdefault(r[0], []).append((r[5] + r[6]) / 2)
        placing.append((rows, {i: np.array(c) for i, c in centres.items()}))
    for q, (rows, centres), turn in zip(products, placing, _lay(products, [c for _, c in placing])):
        verts, lines = q["verts"] @ turn.T, q["lines"] @ turn.T
        # 0.1 mm steps; a product beyond 6.5 m gets coarser ones
        step = max(0.1, float(np.abs(verts).max()) / 32000)
        pack = lambda a, kind: base64.b64encode(np.asarray(a).astype(kind).tobytes()).decode()
        placed = []
        for r in rows:
            a, b = turn @ r[5], turn @ r[6]
            placed.append([*r[:5], *np.round([*np.minimum(a, b), *np.maximum(a, b)], 1).tolist(), r[8], r[7]])
        used |= set(centres)
        data.append({"code": q["code"], "name": about[q["code"]]["name"], "verdict": about[q["code"]]["verdict"], "step": step,
                     "size": np.ptp(verts, axis=0).tolist(), "v": pack(np.round(verts / step), "<i2"),
                     "t": pack(q["tris"], "<u4"), "e": pack(np.round(lines / step), "<i2"), "p": placed,
                     "turned": not np.allclose(turn, np.eye(3))})
    info = {}
    for e in entries:
        if e["id"] in used:
            s = e["shapes"][0]
            info[e["id"]] = {"spec": e["spec"], "mach": s["machining"], "mat": s["material"], "use": e["drawings"],
                             "dim": size_key(s["spec"], s["material"]), "pic": base64.b64encode(s["picture"]).decode()}
    text = json.dumps({"prods": data, "info": info}, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (ROOT / "viewer" / "shared.html").read_text(encoding="utf8").replace("@THEME@", ui.theme()).replace("@DATA@", text)
