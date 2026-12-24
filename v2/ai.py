"""Ask a command-line AI (Claude CLI by default, or Codex CLI) to interpret one drawing.

The AI reads page images and the extracted text list, and answers in a fixed JSON form. It runs in a
fresh temporary folder that holds only this drawing's files. The drawing is sent to the AI service.
"""

import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

NUM = {"type": "number"}
TRIPLE = {"type": "array", "items": NUM}
DIRECTIONS = ["front", "back", "top", "bottom", "left", "right"]


def _obj(props):
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


SCHEMA = _obj({
    "drawing": _obj({
        "code": {"type": "string"}, "name": {"type": "string"}, "material": {"type": "string"},
        "quantity": {"type": "integer"}, "summary": {"type": "string"},
    }),
    "views": {"type": "array", "items": _obj({
        "id": {"type": "string"},
        "role": {"type": "string", "enum": DIRECTIONS + ["section", "detail", "iso", "ignore"]},
        "direction": {"type": "string", "enum": DIRECTIONS + ["none"]},
        "cut_position": NUM,
        "sectioned": {"type": "boolean"},
        "center": TRIPLE,
        "turn": {"type": "integer", "enum": [0, 90, 180, 270]},
        "scale": NUM,
        "note": {"type": "string"},
    })},
    "parts": {"type": "array", "items": _obj({
        "id": {"type": "string"},
        "name": {"type": "string"},
        "kind": {"type": "string", "enum": ["plate", "block", "pipe", "bar", "purchased", "other"]},
        "material": {"type": "string"},
        "shape": {"type": "string", "enum": ["box", "cylinder", "prism"]},
        "axis": {"type": "string", "enum": ["X", "Y", "Z"]},
        "size": TRIPLE,
        "position": TRIPLE,
        "inner_diameter": NUM,
        "profile": {"type": "array", "items": {"type": "array", "items": NUM}},
        "cutouts": {"type": "array", "items": _obj({"min": TRIPLE, "max": TRIPLE})},
        "holes": {"type": "array", "items": _obj({
            "center": TRIPLE, "axis": {"type": "string", "enum": ["X", "Y", "Z"]}, "diameter": NUM, "depth": NUM,
        })},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "note": {"type": "string"},
    })},
    "assumptions": {"type": "array", "items": {"type": "string"}},
    "questions": {"type": "array", "items": {"type": "string"}},
})

RULES = """\
당신은 용접 구조물 도면을 읽고 '용접 전 부품' 구성을 3D로 복원하는 기계 설계자입니다.
작업 폴더 파일:
- page1.png, page2.png ... : 도면 페이지. 주황색 상자와 V번호가 코드가 찾은 뷰입니다.
- views/<뷰id>.png : 각 뷰의 확대 그림. 치수나 형상을 자세히 볼 때 읽으세요.
- drawing.json : 코드가 PDF에서 추출한 표제란(title), 뷰(views: id, page, box[pt], label),
  글자(texts: id, text, at[pt], view, numbers). 치수 값은 그림보다 이 글자 목록이 정확합니다.
먼저 페이지 그림을 모두 읽고, 필요한 뷰 확대 그림과 drawing.json을 읽은 뒤 답하세요.

좌표계(mm): X = 정면도에서 왼쪽→오른쪽(폭), Y = 앞→뒤(깊이, 정면도에서 화면 안쪽), Z = 아래→위(높이).
원점은 조립품 바깥 상자의 왼쪽-앞-아래 모서리로 두고 모든 부품이 X,Y,Z ≥ 0 에 있게 하세요.
투상법은 표제란을 따르며(3rd PROJ = 3각법), 뷰별 화면 축은 다음과 같습니다(u=오른쪽, v=위):
  front: u=X, v=Z   back: u=-X, v=Z   top: u=X, v=Y   bottom: u=X, v=-Y   right: u=Y, v=Z   left: u=-Y, v=Z

부품 규칙:
- 실제로 따로 잘라 용접하는 조각마다 부품 하나입니다. 같은 부품이 여러 개면 각각 따로 적으세요(id 다르게).
- 모든 부품은 축에 나란한 상자(box) 또는 원통(cylinder)입니다. position = 부품을 감싸는 상자의 최소 모서리,
  size = 그 상자의 X,Y,Z 크기. 원통은 axis 방향 길이, 나머지 두 크기 = 외경(같아야 함), 파이프는 inner_diameter.
  box의 axis는 판 두께 방향으로 적으세요. 내경이 없으면 inner_diameter 0.
- 경사판, 삼각 리브, ㄱ자 단면처럼 상자가 아닌 판은 prism: axis = 밀어낸(압출) 방향, profile = 그 축에 수직인
  단면의 꼭짓점 목록 [[a,b], ...] (모델 mm, 3개 이상, 한 방향으로 순서대로). 두 값은 나머지 두 축을 X,Y,Z 순서로
  쓴 것입니다: axis X → [Y,Z], axis Y → [X,Z], axis Z → [X,Y]. position/size의 axis 방향 값이 압출 구간이고,
  나머지 두 값은 profile 범위와 같게 적으세요. 예) Y 방향 두께 10인 직각삼각 리브: axis Y, profile [[0,0],[80,0],[0,60]].
  경사판은 기울어진 판의 네 꼭짓점을 profile로 적고 실제 각도/길이 치수에서 계산하세요. box/cylinder는 profile [].
- 판을 관통하는 큰 개구는 cutouts(제거할 상자 min/max, 모델 좌표), 지름 16 mm 이상 관통 구멍은 holes(depth 0 = 관통).
  지름 16 mm 미만 구멍, M 탭, 볼트 구멍은 적지 마세요. 코드가 도면의 원에서 위치·지름·깊이를 읽어 자동으로
  뚫습니다(그러려면 뷰 역할·축척·방향이 정확해야 합니다). 생략하는 것은 이런 '작은 구멍'뿐입니다.
- 탭 블록, 브래킷, 보강판, 받침, 보스, 링처럼 작은 부품도 따로 잘라 붙이는 조각이면 반드시 부품으로 넣으세요.
  작은 부품의 치수는 상세도(DETAIL, 세부 정보) 치수를 기준으로 합니다.
- 부품끼리 서로 파고들면 안 됩니다. 파이프가 판을 지나가면 판에 구멍(holes)이나 cutouts를 두세요.
- 용접 구조물이므로 모든 부품은 다른 부품과 닿아야 합니다.
- 구매품(소켓, 니플 등)은 외형 치수로 근사하고 kind=purchased.
- 치수는 반드시 기재 치수에서 계산하고, 근거가 된 글자 id(T12, P1T12 등)를 evidence에 id만 하나씩 적으세요(설명 문장 금지).
- 확실하지 않은 치수는 confidence를 낮추고 assumptions에 가정을 적으세요. 사람에게 물을 것은 questions에.

뷰 규칙:
- drawing.json의 모든 뷰 id에 role을 정하세요. 정투상도는 front/back/top/bottom/left/right,
  단면도는 section(direction = 그 단면을 보는 방향, cut_position = 보는 방향 축(front/back은 Y, top/bottom은 Z,
  left/right는 X)에서 절단면의 모델 좌표), 상세도는 detail, 등각도는 iso, 나머지(표, 기호 등)는 ignore.
  상세도(detail): direction = 상세도가 그려진 투상 방향(front/back/top/bottom/left/right), center = 상세도 그림 중심에
  해당하는 모델 좌표 [X,Y,Z], sectioned = 해칭된 단면 상세도면 true(cut_position에 절단면 좌표). 코드는 상세도도
  그 축척으로 검증하므로 작은 부품이 정확해야 합니다. 상세도마다 그 상세도가 보여 주는 부품의 evidence에 상세도 id를
  넣으세요. 부품이 없는 상세도(용접 표시만 등)는 role=ignore.
  나머지 뷰: section이 아니면 direction은 none, cut_position은 0, sectioned는 section일 때만 true, center는 [].
- views에는 쓰는 뷰만 적으세요. ignore 할 뷰(표, 기호, 단면 화살표 등)는 빼도 됩니다(빠진 뷰 = ignore).
- turn: 뷰가 위 화면 축 기준에서 종이 위에 반시계 방향으로 몇 도 돌려 그려졌는지(0, 90, 180, 270).
  예) right 방향 단면을 Z가 오른쪽으로 가게 그렸다면 turn=270. 보통의 정투상도는 0.
- scale은 도면 1 mm가 아닌 '실물 1 mm가 종이에서 몇 mm인지'입니다(1/4 → 0.25). 상세도는 자기 축척.
- 코드는 정투상도와 단면도에 부품을 그 축척으로 투영해 도면 외형선과 비교합니다. 뷰 역할과 축척을 정확히 적으세요.
- 부품을 정하기 전에 정면도·평면도·측면도의 바깥 외곽선(돌출부가 어느 높이·폭 구간에 있는지)을 먼저 확인하세요.

글: summary, name, note, assumptions, questions 등 모든 설명은 한국어로 쓰세요.
"""

LEGEND = ("빨간 선 = 모델의 보이는 선, 주황 = 숨은 선, 자홍색 상자 = 모델에 없는 도면선, 하늘색 상자 = 도면에 없는 모델선, "
          "파란 칠 = 모델이 도면 외곽 밖으로 나온 영역, 초록 상자 = 도면 외곽 안인데 모델이 빈 영역")


def find(provider):
    if provider == "codex":
        exe = shutil.which("codex.exe" if os.name == "nt" else "codex")
        pattern = "openai.chatgpt-*/bin/windows-x86_64/codex.exe"
    else:
        exe = shutil.which("claude.exe" if os.name == "nt" else "claude")
        pattern = "anthropic.claude-code-*/resources/native-binary/claude.exe"
    if exe:
        return exe
    found = sorted((Path.home() / ".vscode" / "extensions").glob(pattern), key=lambda p: p.stat().st_mtime)
    if found:
        return str(found[-1])
    name = "Codex CLI" if provider == "codex" else "Claude CLI"
    raise RuntimeError(f"{name}를 찾지 못했습니다. 설치 후 로그인하세요.")


class AIError(RuntimeError):
    pass


def _clean_env(provider):
    env = os.environ.copy()
    # Use the logged-in subscription account only; never fall back to a key silently.
    drop = ["OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "CODEX_ACCESS_TOKEN"] if provider == "codex" else \
        ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"]
    for key in drop:
        env.pop(key, None)
    return env


def _claude(exe, work, prompt, settings, session=None):
    """One headless Claude call. With `session`, the first call starts a saved session and later calls
    resume it, so the drawing already read stays in context and only the feedback is new."""
    cmd = [exe, "-p", "--output-format", "json", "--json-schema", json.dumps(SCHEMA),
           "--tools", "Read", "--allowedTools", "Read", "--permission-mode", "dontAsk",
           "--strict-mcp-config", "--setting-sources", ""]
    if session is None:
        cmd.append("--no-session-persistence")
    elif session.get("id"):
        cmd += ["--resume", session["id"]]
    else:
        session["spent"] = 0.0
        session["id"] = str(uuid.uuid4())
        session.setdefault("all", []).append(session["id"])
        cmd += ["--session-id", session["id"]]
    if settings.get("model"):
        cmd += ["--model", settings["model"]]
    if settings.get("effort"):
        cmd += ["--effort", settings["effort"]]
    run = subprocess.run(cmd, input=prompt.encode("utf8"), cwd=work, env=_clean_env("claude"),
                         capture_output=True, timeout=settings["timeout_s"], check=False)
    try:
        data = json.loads(run.stdout.decode("utf8", errors="replace"))
    except ValueError:
        raise AIError(f"Claude CLI 응답을 읽지 못했습니다 (종료 코드 {run.returncode}).") from None
    cost = data.get("total_cost_usd")
    if session is not None and cost is not None:  # a resumed session reports its running total
        cost, session["spent"] = cost - session.get("spent", 0.0), cost
    usage = {"cost_usd": cost, "seconds": round((data.get("duration_ms") or 0) / 1000),
             "turns": data.get("num_turns"), "usage": data.get("usage")}
    if data.get("is_error") or not isinstance(data.get("structured_output"), dict):
        raise AIError(f"Claude CLI가 답을 내지 못했습니다: {data.get('subtype')} {str(data.get('result'))[:200]}")
    return data["structured_output"], usage


def _codex(exe, work, prompt, settings, images):
    env = _clean_env("codex")
    env.setdefault("CODEX_HOME", str(Path.home() / ".codex"))
    (work / "schema.json").write_text(json.dumps(SCHEMA), encoding="utf8")
    attach = [a for name in images for a in ("-i", name)]
    cmd = [exe, "exec", "--ephemeral", "--ignore-user-config", "--sandbox", "read-only", "--skip-git-repo-check",
           "--json", "--output-schema", "schema.json", "-o", "result.json", *attach, "-"]
    if settings.get("model"):
        cmd[2:2] = ["-m", settings["model"]]
    run = subprocess.run(cmd, input=prompt.encode("utf8"), cwd=work, env=env, capture_output=True,
                         timeout=settings["timeout_s"], check=False)
    usage = {}
    for line in run.stdout.decode("utf8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "turn.completed":
            usage = {"usage": event.get("usage")}
    if run.returncode or not (work / "result.json").is_file():
        raise AIError(f"Codex CLI가 답을 내지 못했습니다 (종료 코드 {run.returncode}).")
    try:
        return json.loads((work / "result.json").read_text(encoding="utf8")), usage
    except ValueError:
        raise AIError("Codex 답이 JSON 형식이 아닙니다.") from None


def forget(session):
    """Delete the saved Claude session (it holds the drawing images) and its work folder."""
    projects = Path.home() / ".claude" / "projects"
    # Claude keeps a session under a folder named after its working folder, which is ours alone.
    shutil.rmtree(projects / re.sub(r"[^A-Za-z0-9]", "-", str(session["work"])), ignore_errors=True)
    for sid in session.get("all", []):
        for path in projects.glob(f"*/{sid}*"):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
            if path.parent.is_dir() and not any(path.parent.iterdir()):
                path.parent.rmdir()
    shutil.rmtree(session["work"], ignore_errors=True)


def new_session():
    return {"work": Path(mkdtemp(prefix="bom_v2_")), "id": None, "all": []}


def _write(work, files, description):
    for name, data in files.items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (work / "drawing.json").write_text(json.dumps(description, ensure_ascii=False, indent=1), encoding="utf8")


def interpret(files, description, settings, feedback=None, previous=None, hint="", session=None):
    """`files` maps file names (page1.png, views/V1.png, ...) to bytes. Returns (answer, usage).

    With a Claude `session` (from new_session) that already answered once, only the feedback is sent:
    the pages it read are still in its context."""
    provider = settings.get("provider", "claude")
    exe = find(provider)
    if session is not None and provider == "claude" and session.get("id") and feedback:
        session["work"].mkdir(parents=True, exist_ok=True)
        for old in (session["work"] / "check").glob("*.png"):
            old.unlink()
        _write(session["work"], files, description)
        failing = sorted({p.stem for p in (session["work"] / "check").glob("*.png")})
        prompt = (feedback + "\n\n검증 그림: " + ", ".join(f"check/{v}.png" for v in failing) + " (" + LEGEND + ").\n"
                  "할 일:\n"
                  "1. 위 검증 그림을 모두 읽고, 문제가 있는 뷰의 확대 그림 views/<뷰id>.png도 다시 읽으세요.\n"
                  "2. '외곽 불일치'가 있으면 가장 먼저 고치세요. 전체 외곽이 틀리면 창문·구멍을 옮겨도 맞지 않습니다. "
                  "도면 외곽선을 다시 읽고, 모델이 밖으로 나온 자리를 차지한 부품을 줄이거나 나누고, 비어 있는 자리는 채우세요.\n"
                  "3. 문제 하나하나가 무엇인지 판단하세요. '모델에 없는 작은 도면 형상'이 여러 곳 반복되면 보통 빠진 홈, "
                  "단차, 작은 부품입니다. 도면 치수로 크기와 위치를 정해 cutouts나 부품으로 넣으세요.\n"
                  "4. 이전 답과 같은 답을 내지 마세요. 고친 점과 고치지 않은 이유를 assumptions에 문제별로 적으세요(한국어).\n"
                  "5. 고친 전체 답을 정해진 JSON 형식으로 내세요.")
        return _claude(exe, session["work"], prompt, settings, session)
    prompt = RULES
    if hint.strip():
        prompt += "\n사용자 추가 지시:\n" + hint.strip() + "\n"
    prompt += "\n도면 요약: " + json.dumps(
        {"code": description["code"], "title": description["title"], "pages": len(description["pages"]),
         "views": [{k: v[k] for k in ("id", "page", "size_mm_on_paper", "label")} for v in description["views"]]},
        ensure_ascii=False)
    if feedback:
        prompt += "\n\n" + feedback + "\n\n이전 답(JSON):\n" + json.dumps(previous, ensure_ascii=False)
        prompt += "\n검증 그림 check/<뷰id>.png: " + LEGEND + "."
    prompt += "\n\n정해진 JSON 형식으로만 답하세요."
    if session is not None and provider == "claude":
        session["id"] = None  # a fresh start (first round, or a resume that failed)
        session["work"].mkdir(parents=True, exist_ok=True)
        _write(session["work"], files, description)
        return _claude(exe, session["work"], prompt, settings, session)
    with TemporaryDirectory(prefix="bom_v2_") as tmp:
        work = Path(tmp)
        _write(work, files, description)
        if provider == "codex":
            pages = [n for n in files if n.startswith("page")] + [n for n in files if n.startswith("check/")]
            return _codex(exe, work, prompt, settings, pages)
        return _claude(exe, work, prompt, settings)
