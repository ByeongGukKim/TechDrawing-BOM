"""One explicit review request. Never silently forward a failed request to another account."""

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

API = "OpenAI API"
CLI = "Codex CLI"


def preferred():
    return API if os.getenv("OPENAI_API_KEY", "").strip() else CLI


def model(provider):
    return os.getenv("BOM_OPENAI_MODEL", "gpt-5.4-mini") if provider == API else "codex-default"


def images(value):
    return [value] if isinstance(value, bytes) else value


class ProviderError(RuntimeError):
    def __init__(self, message, reason, usage=None):
        super().__init__(message)
        self.reason = reason
        self.usage = usage or {}


def parse_answer(text, usage):
    try:
        return json.loads(text), usage
    except (ValueError, TypeError) as exc:
        raise ProviderError("AI 결과가 올바른 JSON 형식이 아닙니다.", "invalid_json", usage) from exc


def call_api(prompt, image, schema):
    token = os.getenv("OPENAI_API_KEY", "").strip()
    if not token:
        raise RuntimeError("OPENAI_API_KEY 설정을 확인하세요.")
    body = {
        "model": model(API),
        "store": False,
        "max_output_tokens": 6000,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    *[
                        {
                            "type": "input_image",
                            "detail": "high",
                            "image_url": "data:image/png;base64,"
                            + base64.b64encode(png).decode("ascii"),
                        }
                        for png in images(image)
                    ],
                ],
            }
        ],
        "text": {
            "format": {"type": "json_schema", "name": "weld_review", "strict": True, "schema": schema}
        },
    }
    try:
        response = requests.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": "Bearer " + token},
            json=body,
            timeout=(10, 180),
            allow_redirects=False,
        )
    except requests.RequestException:
        raise ProviderError("OpenAI API 연결 실패 또는 응답 시간 초과", "api_connection") from None
    if response.status_code != 200:
        raise ProviderError(
            f"OpenAI API 응답 {response.status_code} · 키, 모델 권한과 한도를 확인하세요.",
            f"http_{response.status_code}",
        )
    data = response.json()
    usage = data.get("usage") or {}
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens")
    if cached is not None:
        usage["cached_input_tokens"] = cached
    if data.get("status") != "completed":
        raise ProviderError("AI 응답이 완료되지 않았습니다.", "incomplete", usage)
    for msg in data["output"]:
        for block in msg.get("content", []):
            if block["type"] == "output_text":
                return parse_answer(block["text"], usage)
    raise ProviderError("구조 검토 결과를 받지 못했습니다.", "empty_answer", usage)


def find_cli():
    exe = shutil.which("codex.exe" if os.name == "nt" else "codex")
    if exe:
        return exe
    extensions = Path.home() / ".vscode" / "extensions"
    candidates = list(extensions.glob("openai.chatgpt-*/bin/windows-x86_64/codex.exe"))
    if candidates:
        return str(max(candidates, key=lambda p: p.stat().st_mtime))
    raise RuntimeError("Codex CLI가 없습니다. 설치 후 codex login을 실행하세요.")


def call_cli(prompt, image, schema):
    exe = find_cli()
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "CODEX_ACCESS_TOKEN"):
        env.pop(key, None)
    env.setdefault("CODEX_HOME", str(Path.home() / ".codex"))
    with TemporaryDirectory(prefix="bom_review_") as tmp:
        work = Path(tmp)
        opts = {"cwd": work, "env": env, "capture_output": True}
        status = subprocess.run([exe, "login", "status"], timeout=20, check=False, **opts)
        if (
            status.returncode
            or b"logged in using chatgpt" not in (status.stdout + status.stderr).lower()
        ):
            raise RuntimeError("codex login으로 ChatGPT 계정에 로그인하세요.")
        attachments = []
        for i, png in enumerate(images(image)):
            name = f"view-{i}.png"
            (work / name).write_bytes(png)
            attachments.extend(["-i", name])
        (work / "schema.json").write_text(json.dumps(schema), encoding="utf8")
        cmd = [
            exe,
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--json",
            "--output-schema",
            "schema.json",
            "-o",
            "result.json",
            *attachments,
            "-",
        ]
        run = subprocess.run(cmd, input=prompt.encode("utf8"), timeout=240, check=False, **opts)
        usage = {}
        for line in run.stdout.decode("utf8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") == "turn.completed":
                usage = event.get("usage") or {}
        if run.returncode or not (work / "result.json").is_file():
            # Map errors to a safe code. The output streams may include drawing content.
            output = (run.stderr + run.stdout).lower()
            category = next(
                (
                    reason
                    for needle, reason in [
                        (b"usage limit", "quota"),
                        (b"rate limit", "quota"),
                        (b"unauthorized", "auth"),
                        (b"invalid schema", "schema"),
                        (b"timed out", "timeout"),
                        (b"connection", "network"),
                    ]
                    if needle in output
                ),
                "execution",
            )
            raise ProviderError(
                f"Codex 검토 중단 · {category} (종료 코드 {run.returncode})",
                f"cli_{category}_{run.returncode}",
                usage,
            )
        return parse_answer((work / "result.json").read_text(encoding="utf8"), usage)
