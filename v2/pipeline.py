"""v2 analysis: the AI interprets each drawing, the code verifies it, and failures go back to the AI.

  python v2\\pipeline.py drawing.pdf [--hint "..."] [--rounds 3] [--provider claude|codex] [--effort low|medium|high]
  python v2\\pipeline.py drawing.pdf --answer answer.json      verify a given answer, no AI

Writes v2\\output\\<time>_<name>\\ with one folder per drawing and BOM.xlsx for all of them, and puts each
drawing's BOM into the parts library (not with --answer or --out).
"""

import argparse
import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ai
import extract
import holes
import identity
import library
import model3d
import outputs
import snap
import tapcheck
import verify


def settings(**override):
    s = json.loads((HERE / "settings.json").read_text(encoding="utf8"))
    s.update({k: v for k, v in override.items() if v not in (None, "")})
    return s


def progress(pct, msg):
    print("PROGRESS " + json.dumps({"pct": pct, "msg": msg}, ensure_ascii=False), flush=True)


def png(img):
    ok, data = cv2.imencode(".png", img)
    return data.tobytes()


def score(report):
    if not report.get("views"):
        return -1.0
    f = [2 * r["explained"] * r["supported"] / max(r["explained"] + r["supported"], 1e-9) for r in report["views"]]
    return (sum(f) / len(f) - 0.1 * len(report["clashes"]) - 0.1 * max(len(report["groups"]) - 1, 0)
            - 0.2 * len(report["structure"]) + (1 if report["passed"] else 0)
            - 0.05 * sum(not v["ok"] for v in report.get("parts", {}).values())
            - 0.05 * len(report.get("unused_details", [])))


def clean(report):
    """Report without the drawn polylines, for saving."""
    out = dict(report)
    out["views"] = [{k: v for k, v in r.items() if k != "lines"} for r in report["views"]]
    return out


def analyse(pdf, code, pages, folder, cfg, hint="", answer_file=None, step=(0, 100)):
    folder.mkdir(parents=True, exist_ok=True)
    description = extract.describe(code, pages)
    (folder / "drawing.json").write_text(json.dumps(description, ensure_ascii=False, indent=1), encoding="utf8")
    files, plain = {}, {}
    long_side = cfg["page_long_side_px"]
    for k, p in enumerate(pages, 1):
        views = [v for v in description["views"] if v["page"] == k]
        img, zoom = extract.render(p["index"], pdf, long_side, [v["box"] for v in views], [v["id"] for v in views])
        files[f"page{k}.png"] = png(img)
        base, _ = extract.render(p["index"], pdf, long_side)
        plain[k] = (base, zoom)
        for v in views:
            x0, y0, x1, y1 = (int(c * zoom) for c in v["box"])
            m = int(30 * zoom)
            crop = base[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
            if crop.size:
                files[f"views/{v['id']}.png"] = png(crop)
    for name, data in files.items():
        if name.startswith("page"):
            (folder / name).write_bytes(data)
    lo, hi = step
    rounds = 1 if answer_file else cfg["rounds"]
    history = []
    session = ai.new_session() if not answer_file else None
    try:
        _rounds(code, files, description, pages, plain, cfg, hint, answer_file, folder, (lo, hi), rounds, history, session)
    finally:
        if session is not None:
            ai.forget(session)
    _, best_round, answer, report, shapes = max(history, key=lambda h: (h[0], h[1]))
    return _finish(code, description, plain, folder, cfg, history, best_round, answer, report, shapes)


def _rounds(code, files, description, pages, plain, cfg, hint, answer_file, folder, step, rounds, history, session):
    """Ask, verify and feed back until the answer passes, stops improving, or the rounds run out."""
    lo, hi = step
    previous = feedback = None
    for n in range(1, rounds + 1):
        progress(lo + (hi - lo) * (n - 1) / rounds, f"{code} · AI 해석 {n}회차" if not answer_file else f"{code} · 답 검증")
        started = time.monotonic()
        if answer_file:
            answer, usage = json.loads(Path(answer_file).read_text(encoding="utf8")), {"source": str(answer_file)}
        else:
            for attempt in (1, 2):
                try:
                    answer, usage = ai.interpret(files, description, cfg, feedback, previous, hint, session)
                    break
                except (ai.AIError, OSError, ValueError) as exc:
                    if attempt == 2:
                        raise
                    if session is not None:
                        session["id"] = None  # start over with the full prompt
                    progress(lo, f"{code} · AI 응답 오류, 다시 요청: {exc}")
        usage["wall_seconds"] = round(time.monotonic() - started)
        (folder / f"ai_round{n}.json").write_text(json.dumps(answer, ensure_ascii=False, indent=1), encoding="utf8")
        progress(lo + (hi - lo) * (n - 0.4) / rounds, f"{code} · 코드 검증 {n}회차")
        report, shapes = verify.run(answer, description, pages, cfg)
        # Once the views are placed, parts go onto the drawn lines and small holes come from the drawn circles;
        # then check again.
        answer, moved, resized = snap.snap(answer, report, description, pages)
        answer, drilled, hole_warnings = holes.add(answer, description, pages, report, cfg)
        if drilled or moved or resized:
            report, shapes = verify.run(answer, description, pages, cfg)
        # Parts whose holes do not agree with the drawing's notes are marked for a person to look at.
        report["warnings"] = report.get("warnings", []) + hole_warnings + tapcheck.mark(answer, description, pages, report)
        report["holes_added"], report["moved_mm"], report["resized_mm"] = drilled, moved, resized
        (folder / f"model_round{n}.json").write_text(json.dumps(answer, ensure_ascii=False, indent=1), encoding="utf8")
        report["usage"] = usage
        (folder / f"verify_round{n}.json").write_text(json.dumps(clean(report), ensure_ascii=False, indent=1),
                                                     encoding="utf8")
        best = max((h[0] for h in history), default=None)
        history.append((score(report), n, answer, report, shapes))
        print(f"{code} round {n}: {'통과' if report['passed'] else '검토 필요'} · " + " / ".join(report["reasons"][:6]),
              flush=True)
        if report["passed"]:
            break
        if best is not None and score(report) <= best + cfg.get("min_gain", 0.01):
            print(f"{code} round {n}: 나아지지 않아 멈춤", flush=True)
            break
        feedback, previous = verify.feedback(report), answer
        files = {k: v for k, v in files.items() if not k.startswith("check/")}
        for r in report["views"]:
            if "placement" in r and verify.view_fails(r, cfg["gate"]):
                info = next(v for v in description["views"] if v["id"] == r["id"])
                base, zoom = plain[info["page"]]
                files[f"check/{r['id']}.png"] = png(verify.overlay(base, zoom, r, info["box"]))


def _finish(code, description, plain, folder, cfg, history, best_round, answer, report, shapes):
    check = folder / "check"
    check.mkdir(exist_ok=True)
    for r in report["views"]:
        if "placement" in r:
            info = next(v for v in description["views"] if v["id"] == r["id"])
            base, zoom = plain[info["page"]]
            cv2.imwrite(str(check / f"{r['id']}.png"), verify.overlay(base, zoom, r, info["box"]))
    good = [(p, s) for p, s in zip(answer["parts"], shapes) if s is not None]
    parts = [p for p, _ in good]
    verdict = "통과" if report["passed"] else "검토 필요"
    items = identity.group(parts, description["title"].get("material", ""))
    records = outputs.models(parts, [s for _, s in good], items)
    title = f"{code} {answer['drawing'].get('name', '')}".strip()
    (folder / "viewer.html").write_bytes(outputs.viewer(records, title, verdict))
    if good:
        (folder / "model.step").write_bytes(model3d.step([s for _, s in good]))
    quantity = answer["drawing"].get("quantity") or 1
    rows = outputs.bom_rows(items, quantity)
    result = {
        "code": code, "name": answer["drawing"].get("name", ""), "verdict": verdict, "reasons": report["reasons"],
        "warnings": report.get("warnings", []), "best_round": best_round, "rounds": len(history), "quantity": quantity,
        "summary": answer["drawing"].get("summary", ""), "assumptions": answer["assumptions"],
        "questions": answer["questions"], "bom": rows,
        "views": [{k: r.get(k) for k in ("id", "direction", "role", "scale", "explained", "supported", "problems")}
                  for r in report["views"]],
        "clashes": report["clashes"], "groups": report["groups"], "parts_check": report.get("parts", {}),
        "unused_details": report.get("unused_details", []),
        "usage": [h[3].get("usage") for h in sorted(history, key=lambda h: h[1])],
    }
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description="v2: AI 해석 + 코드 검증")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--hint", default="")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--provider", choices=["claude", "codex"])
    parser.add_argument("--model")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--answer", help="AI 대신 이 JSON 답을 검증")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--only", nargs="*", help="이 도면번호만 분석")
    args = parser.parse_args()
    cfg = settings(rounds=args.rounds, provider=args.provider, model=args.model, effort=args.effort)
    pdf = args.pdf.resolve(strict=True)
    root = args.out or HERE / "output" / f"{datetime.now():%Y%m%d_%H%M%S}_{pdf.stem[:40]}"
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(pdf, root / "source.pdf")
    progress(2, "도면 읽는 중")
    drawings = extract.group_by_drawing(extract.read(pdf))
    if args.only:
        drawings = [d for d in drawings if d[0] in args.only]
    (root / "job.json").write_text(json.dumps({"pdf": pdf.name, "provider": cfg["provider"], "hint": args.hint,
                                               "answer": bool(args.answer),
                                               "drawings": [c for c, _ in drawings]}, ensure_ascii=False, indent=1),
                                   encoding="utf8")
    results, sheets = [], []
    span = 95 / max(len(drawings), 1)
    for i, (code, pages) in enumerate(drawings):
        try:
            result = analyse(pdf, code, pages, root / code, cfg, args.hint, args.answer,
                             (3 + i * span, 3 + (i + 1) * span))
        except Exception as exc:  # noqa: BLE001 - one failed drawing must not stop the others
            traceback.print_exc()
            result = {"code": code, "verdict": "실패", "reasons": [f"{type(exc).__name__}: {exc}"], "bom": []}
            (root / code).mkdir(exist_ok=True)
            (root / code / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf8")
        results.append(result)
        notes = [f"판정 사유: {r}" for r in result.get("reasons", [])] + \
                [f"가정: {a}" for a in result.get("assumptions", [])] + [f"확인 필요: {q}" for q in result.get("questions", [])]
        sheets.append((code, result.get("bom", []), result["verdict"], notes))
    (root / "BOM.xlsx").write_bytes(outputs.workbook(sheets))
    (root / "summary.json").write_text(json.dumps(
        [{k: r.get(k) for k in ("code", "name", "verdict", "reasons")} for r in results], ensure_ascii=False, indent=1),
        encoding="utf8")
    if not args.answer and not args.out:
        progress(98, "부품 목록에 등록 중")
        for r in results:
            if r["verdict"] != "실패":
                try:
                    library.register(root / r["code"])
                except Exception:  # noqa: BLE001 - the analysis itself is saved; the parts page retries
                    traceback.print_exc()
    progress(100, "완료")
    print("OUTPUT:", root, flush=True)


if __name__ == "__main__":
    main()
