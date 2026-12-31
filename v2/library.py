"""The parts library: one BOM per drawing (its latest analysis) and one ID per distinct part.

  python v2\\library.py            register the analyses in v2\\output that are not in the library yet

Everything stays in v2\\data\\parts.db on this PC and no AI is called. IDs are proposals (P-0001 ...):
people may change them, and a changed ID stays with its shape when more drawings come in. Shapes that
are given the same ID are listed as one part.
"""

import json
import re
import sqlite3
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import identity  # noqa: E402
import model3d  # noqa: E402
import outputs  # noqa: E402

DB = HERE / "data" / "parts.db"
OUTPUT = HERE / "output"
RUN = re.compile(r"^\d{8}_\d{6}_")
TABLES = """
CREATE TABLE IF NOT EXISTS drawings (code TEXT PRIMARY KEY, name TEXT, verdict TEXT, reasons TEXT, quantity INTEGER,
                                     run TEXT, registered TEXT);
CREATE TABLE IF NOT EXISTS shapes (uid INTEGER PRIMARY KEY AUTOINCREMENT, part_id TEXT NOT NULL, edited INTEGER DEFAULT 0,
                                   material TEXT, kind TEXT, spec TEXT, machining TEXT, part TEXT, features TEXT,
                                   picture BLOB, created TEXT);
CREATE TABLE IF NOT EXISTS bom (code TEXT, uid INTEGER, name TEXT, quantity INTEGER, total INTEGER, members TEXT,
                                confidence TEXT, evidence TEXT, noted_material TEXT, note TEXT, checks TEXT,
                                PRIMARY KEY (code, uid));
CREATE TABLE IF NOT EXISTS counter (next INTEGER);
"""


@contextmanager
def connect(db=None):
    """One transaction: all of it is saved, or nothing when something fails."""
    path = Path(db or DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=60, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(TABLES)
        con.execute("BEGIN IMMEDIATE")
        if "checks" not in [c["name"] for c in con.execute("PRAGMA table_info(bom)")]:
            con.execute("ALTER TABLE bom ADD COLUMN checks TEXT")  # a library made before this column existed
        yield con
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()


# ---------------------------------------------------------------- registering analyses
def _new_id(con):
    """The next unused P-number. A number is never given twice, even after its part is gone."""
    row = con.execute("SELECT next FROM counter").fetchone()
    n = row["next"] if row else 1
    while con.execute("SELECT 1 FROM shapes WHERE part_id = ?", (f"P-{n:04d}",)).fetchone():
        n += 1
    con.execute("DELETE FROM counter")
    con.execute("INSERT INTO counter VALUES (?)", (n + 1,))
    return f"P-{n:04d}"


def drawing_key(code, pdf):
    """The drawing number; a drawing without one is known by its file name instead."""
    if not code.startswith("PAGE"):
        return code
    stem = Path(pdf).stem
    while RUN.match(stem):  # upload time stamps
        stem = RUN.sub("", stem, count=1)
    return f"{stem} {code}"


def register(folder, db=None):
    """Put one analysed drawing (<run>\\<drawing number>) into the library, in place of its earlier BOM."""
    folder = Path(folder)
    result = json.loads((folder / "result.json").read_text(encoding="utf8"))
    if result["verdict"] == "실패":
        return None  # a failed run never replaces a good one
    answer = json.loads((folder / f"model_round{result['best_round']}.json").read_text(encoding="utf8"))
    title = json.loads((folder / "drawing.json").read_text(encoding="utf8"))["title"].get("material", "")
    pdf = json.loads((folder.parent / "job.json").read_text(encoding="utf8"))["pdf"]
    code, quantity = drawing_key(result["code"], pdf), max(result.get("quantity") or 1, 1)
    items, skipped = [], []
    for members, material, f in identity.group([model3d.normalize(p) for p in answer["parts"]], title):
        if f is None:
            skipped += [p["id"] for p in members]
        else:
            items.append((members, material, f, outputs.picture(model3d.solid(members[0]))))
    now = datetime.now().isoformat(timespec="seconds")
    with connect(db) as con:
        known = {}
        for row in con.execute("SELECT uid, material, features FROM shapes ORDER BY uid"):
            known.setdefault(row["material"], []).append((row["uid"], json.loads(row["features"])))
        con.execute("DELETE FROM bom WHERE code = ?", (code,))
        reasons = {}
        for members, material, f, image in items:
            p = members[0]
            uid = next((u for u, g in known.get(material, []) if identity.same(g, f)), None)
            if uid is None:
                uid = con.execute(
                    "INSERT INTO shapes (part_id, material, kind, spec, machining, part, features, picture, created)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (_new_id(con), material, outputs.KIND_KO.get(p["kind"], p["kind"]), outputs.spec(p),
                     outputs.machining(p), json.dumps({k: v for k, v in p.items() if k != "checks"}, ensure_ascii=False),
                     json.dumps(f), image, now)).lastrowid
            reasons[uid] = outputs.checks(members, reasons.get(uid, []))
            con.execute(
                "INSERT INTO bom (code, uid, name, quantity, total, members, confidence, evidence, noted_material, note,"
                " checks) VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT (code, uid) DO UPDATE SET"
                " quantity = quantity + excluded.quantity, total = total + excluded.total,"
                " members = members || ', ' || excluded.members, checks = excluded.checks",
                (code, uid, p["name"], len(members), len(members) * quantity, ", ".join(m["id"] for m in members),
                 min((m["confidence"] for m in members), key=["low", "medium", "high"].index),
                 ", ".join(p["evidence"]), p["material"], p["note"], json.dumps(reasons[uid], ensure_ascii=False)))
        con.execute("INSERT OR REPLACE INTO drawings VALUES (?,?,?,?,?,?,?)",
                    (code, result.get("name", ""), result["verdict"], json.dumps(result["reasons"], ensure_ascii=False),
                     quantity, folder.parent.name, now))
        # Proposed IDs that no drawing uses any more go; an ID someone chose stays.
        con.execute("DELETE FROM shapes WHERE edited = 0 AND uid NOT IN (SELECT uid FROM bom)")
    return {"code": code, "items": len(items), "skipped": skipped}


def pending(output=None, db=None):
    """Drawing folders whose analysis is newer than what the library holds: the latest one per drawing."""
    with connect(db) as con:
        have = {r["code"]: r["run"][:15] for r in con.execute("SELECT code, run FROM drawings")}
    latest = {}
    for path in sorted(Path(output or OUTPUT).glob("*/*/result.json")):
        run = path.parent.parent
        try:
            job = json.loads((run / "job.json").read_text(encoding="utf8"))
            result = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        if not RUN.match(run.name) or job.get("answer") or result.get("verdict") in (None, "실패"):
            continue  # hand-made answers and failures are not data
        key = drawing_key(result["code"], job["pdf"])
        if run.name[:15] > have.get(key, ""):
            latest[key] = path.parent
    return list(latest.values())


def sync(output=None, db=None):
    """Register everything pending. Returns (registered, problems)."""
    done, problems = [], []
    for folder in pending(output, db):
        try:
            done.append(register(folder, db))
        except Exception as exc:  # noqa: BLE001 - one unreadable result must not hide the others
            problems.append(f"{folder.name}: {type(exc).__name__}: {exc}")
    return done, problems


# ---------------------------------------------------------------- reading and editing
def parts(db=None):
    """One entry per ID: its shapes, how many each drawing uses, and per drawing why a person should look at it."""
    with connect(db) as con:
        shapes = con.execute("SELECT uid, part_id, material, kind, spec, machining, picture FROM shapes ORDER BY uid").fetchall()
        used = con.execute("SELECT code, uid, name, quantity, total, checks FROM bom ORDER BY code").fetchall()
    out, by_uid = {}, {}
    for s in shapes:
        entry = out.setdefault(s["part_id"], {"id": s["part_id"], "shapes": [], "names": Counter(), "drawings": {}, "total": 0,
                                               "checks": {}})
        entry["shapes"].append(dict(s))
        by_uid[s["uid"]] = entry
    for u in used:
        entry = by_uid[u["uid"]]
        entry["names"][u["name"]] += 1
        entry["drawings"][u["code"]] = entry["drawings"].get(u["code"], 0) + u["quantity"]
        entry["total"] += u["total"]
        for reason in json.loads(u["checks"] or "[]"):
            seen = entry["checks"].setdefault(u["code"], [])
            if reason not in seen:
                seen.append(reason)
    for e in out.values():
        more = len(e["shapes"]) - 1
        e["spec"] = e["shapes"][0]["spec"] + (f" 외 형상 {more}개" if more else "")
    return sorted(out.values(), key=lambda e: e["id"])


def size(db=None):
    """How many drawings and how many part IDs the library holds."""
    with connect(db) as con:
        return tuple(con.execute("SELECT (SELECT COUNT(*) FROM drawings), (SELECT COUNT(DISTINCT part_id) FROM shapes)").fetchone())


def drawings(db=None):
    with connect(db) as con:
        return [dict(r, reasons=json.loads(r["reasons"])) for r in con.execute("SELECT * FROM drawings ORDER BY code")]


def bom(code=None, db=None):
    """BOM rows with part IDs, of one drawing or of all."""
    with connect(db) as con:
        rows = con.execute("SELECT * FROM bom JOIN shapes USING (uid) WHERE ? IS NULL OR code = ? ORDER BY code, bom.rowid",
                           (code, code)).fetchall()
    return [{"도면번호": r["code"], "부품 ID": r["part_id"], "부품명": r["name"], "종류": r["kind"], "재질": r["material"],
             "규격": r["spec"], "가공": r["machining"], outputs.CHECK: " / ".join(json.loads(r["checks"] or "[]")),
             "수량(1개당)": r["quantity"], "총수량": r["total"], "확신": r["confidence"], "구성 id": r["members"],
             "근거": r["evidence"], "재질 표기": r["noted_material"], "비고": r["note"]} for r in rows]


def shape_part(uid, db=None):
    """The stored part, to rebuild its solid."""
    with connect(db) as con:
        return json.loads(con.execute("SELECT part FROM shapes WHERE uid = ?", (uid,)).fetchone()["part"])


def rename(changes, db=None):
    """{shape uid: new ID}. An ID that is already in use joins the shapes under it."""
    clean = {uid: " ".join(str(new or "").split()) for uid, new in changes.items()}
    if not all(0 < len(new) <= 40 for new in clean.values()):
        raise ValueError("ID는 1~40자로 적어 주세요.")
    with connect(db) as con:
        for uid, new in clean.items():
            con.execute("UPDATE shapes SET part_id = ?, edited = 1 WHERE uid = ?", (new, uid))


def workbook(db=None):
    """Excel file: the parts with their quantity in every drawing, all BOMs, and the drawings."""
    dwg, entries = drawings(db), parts(db)
    codes = [d["code"] for d in dwg]
    listing = []
    for e in entries:
        s = e["shapes"][0]
        listing.append({"부품 ID": e["id"], "부품명": e["names"].most_common(1)[0][0] if e["names"] else "", "종류": s["kind"],
                        "재질": s["material"], "규격": e["spec"], "가공": s["machining"],
                        outputs.CHECK: " / ".join(f"{c}: {r}" for c, rs in e["checks"].items() for r in rs),
                        "사용 도면 수": len(e["drawings"]),
                        "총수량": e["total"], **{c: e["drawings"].get(c) for c in codes}})
    sheets = [("부품 목록", listing, (12, 24, 9, 16, 34, 34, 34, 8, 8) + (9,) * len(codes)),
              ("도면별 BOM", bom(db=db), (17, 12, 24, 9, 16, 34, 34, 34, 8, 8, 8, 24, 20, 20, 40)),
              ("도면", [{"도면번호": d["code"], "도면명": d["name"], "판정": d["verdict"], "제작 수량": d["quantity"],
                       "분석": d["run"][:15], "판정 사유": " / ".join(d["reasons"])} for d in dwg], (17, 26, 10, 8, 16, 90))]
    book = Workbook()
    book.remove(book.active)
    for name, rows, widths in sheets:
        ws = book.create_sheet(name)
        columns = list(rows[0]) if rows else ["(없음)"]
        ws.append(columns)
        for r in rows:
            ws.append([r[c] for c in columns])
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                if isinstance(cell.value, str):
                    cell.data_type = "s"  # never a formula
        for cell, width in zip(ws[1], widths):
            cell.font, cell.fill = Font(bold=True), PatternFill("solid", fgColor="DCE6F5")
            ws.column_dimensions[cell.column_letter].width = width
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
    buf = BytesIO()
    book.save(buf)
    return buf.getvalue()


if __name__ == "__main__":
    registered, failed = sync()
    for r in registered:
        print(f"{r['code']}: 부품 {r['items']}종" + (f", 형상을 만들지 못해 뺀 부품 {r['skipped']}" if r["skipped"] else ""))
    print("\n".join(f"실패 {p}" for p in failed) or f"등록 {len(registered)}장 · {DB}")
    sys.exit(bool(failed))
