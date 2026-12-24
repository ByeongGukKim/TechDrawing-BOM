"""Manage a local analysis process without blocking on stdout."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from uuid import uuid4

from run_local import BASE, ORIGINAL_HASH
from pathlib import Path


def launch(pdf, started, names=()):
    """`names` holds the uploaded file name of each page, used when a page has no readable number."""
    script = "run_local.py" if pdf.stem == ORIGINAL_HASH else "analyze_pdf.py"
    folder = BASE / "output" / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}.log"
    with log.open("xb") as out:
        out.write(f"{script} {pdf.name}\n".encode())
        proc = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-u", str(BASE / script), str(pdf)],
            cwd=BASE, stdout=out, stderr=subprocess.STDOUT,
            env=dict(os.environ, BOM_PROGRESS="1", PYTHONIOENCODING="utf-8", BOM_NAMES=json.dumps(list(names))),
        )
    return dict(process=proc, log=log, started=started, last=time.monotonic(),
                event=(5, "분석기 시작", ""), offset=0, root=None, error="")


def poll(job):
    # Read through the last complete line, including final output after process exit.
    code = job["process"].poll()
    with job["log"].open("rb") as stream:
        stream.seek(job["offset"])
        for raw in stream:
            if code is None and not raw.endswith(b"\n"):
                break
            job["offset"] += len(raw)
            line = raw.decode("utf8", errors="replace").strip()
            if line.startswith("BOM_PROGRESS "):
                job["event"] = json.loads(line.split(" ", 1)[1])
                job["last"] = time.monotonic()
            elif line.startswith("OUTPUT:"):
                job["root"] = Path(line.partition(":")[2].strip())
            elif line and not line.startswith("subprocess.CalledProcessError"):
                job["error"] = line
    if code is None:
        return None
    if code:
        raise ValueError(job["error"] or f"분석기 종료 코드 {code}")
    root = job["root"]
    required = ("bom_data.json", "reports/BOM_common.pdf", "BOM_통합분석.xlsx")
    if not root or not all((root / name).is_file() for name in required):
        raise ValueError("분석 결과 파일을 찾지 못했습니다.")
    docs = json.loads((root / "bom_data.json").read_text(encoding="utf8"))["docs"]
    if any(not (root / "reports" / f"{doc[0]}.pdf").is_file() for doc in docs):
        raise ValueError("도면별 PDF가 누락되었습니다.")
    return root
