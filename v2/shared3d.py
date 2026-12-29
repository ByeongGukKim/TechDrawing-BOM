"""3D comparison of products: which parts they share, and where each part sits in every product.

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
        rows.append([p["id"], nt, len(t), ne, len(e), v.min(axis=0) + at, v.max(axis=0) + at])
        verts.append(v + at)
        tris.append(t + nv)
        lines.append(e + at)
        nv, nt, ne = nv + len(v), nt + len(t), ne + len(e)
    verts, lines = np.concatenate(verts), np.concatenate(lines)
    middle = (verts.min(axis=0) + verts.max(axis=0)) / 2
    for r in rows:
        r[5], r[6] = r[5] - middle, r[6] - middle
    return {"code": code, "verts": verts - middle, "tris": np.concatenate(tris), "lines": lines - middle, "parts": rows}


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


def partners(code, entries, limit=3):
    """The drawings that share the most parts with `code`: [(code, number of shared IDs)]."""
    count = {}
    for e in entries:
        if code in e["drawings"]:
            for other in e["drawings"]:
                if other != code:
                    count[other] = count.get(other, 0) + 1
    return sorted(count.items(), key=lambda c: (-c[1], c[0]))[:limit]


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


def page(products, entries, drawings):
    """The viewer as one HTML text. `products` = results of product(), the first one is shown large.

    All are turned to lie like the flattest one, so the same place can be compared from the same side."""
    about = {d["code"]: d for d in drawings}
    data, used, placing = [], set(), []
    for q in products:
        part_id = {m: r["부품 ID"] for r in library.bom(q["code"]) for m in r["구성 id"].split(", ")}
        rows = [(part_id[r[0]], *r[1:]) for r in q["parts"] if r[0] in part_id]
        centres = {}
        for r in rows:
            centres.setdefault(r[0], []).append((r[5] + r[6]) / 2)
        placing.append((rows, {i: np.array(c) for i, c in centres.items()}))
    flat = int(np.argmin([np.ptp(q["verts"][:, 2]) for q in products]))
    for q, (rows, centres) in zip(products, placing):
        turn = np.eye(3) if q is products[flat] else best_turn(centres, placing[flat][1])
        verts, lines = q["verts"] @ turn.T, q["lines"] @ turn.T
        # 0.1 mm steps; a product beyond 6.5 m gets coarser ones
        step = max(0.1, float(np.abs(verts).max()) / 32000)
        pack = lambda a, kind: base64.b64encode(np.asarray(a).astype(kind).tobytes()).decode()
        placed = []
        for r in rows:
            a, b = turn @ r[5], turn @ r[6]
            placed.append([*r[:5], *np.round([*np.minimum(a, b), *np.maximum(a, b)], 1).tolist()])
        used |= set(centres)
        data.append({"code": q["code"], "name": about[q["code"]]["name"], "verdict": about[q["code"]]["verdict"], "step": step,
                     "size": np.ptp(verts, axis=0).tolist(), "v": pack(np.round(verts / step), "<i2"),
                     "t": pack(q["tris"], "<u4"), "e": pack(np.round(lines / step), "<i2"), "p": placed})
    info = {}
    for e in entries:
        if e["id"] in used:
            s = e["shapes"][0]
            info[e["id"]] = {"spec": e["spec"], "mach": s["machining"], "mat": s["material"], "use": e["drawings"],
                             "dim": size_key(s["spec"], s["material"]), "pic": base64.b64encode(s["picture"]).decode()}
    text = json.dumps({"prods": data, "info": info}, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (ROOT / "viewer" / "shared.html").read_text(encoding="utf8").replace("@DATA@", text)
