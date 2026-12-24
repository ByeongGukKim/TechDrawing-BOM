BP BOM 도면 분석 키트

  v1\   기존 방식. 규칙 기반 코드가 도면을 분석합니다.          실행: start_v1.bat  → http://localhost:8501
  v2\   새 방식. AI(Claude CLI 또는 Codex CLI)가 해석하고 코드가 검증합니다.
                                                               실행: start_v2.bat  → http://localhost:8502
  input\         분석할 도면을 넣어 두는 곳(두 버전 공용)
  .venv\         Python 가상환경(두 버전 공용). 설치: py -m venv .venv
                 .\.venv\Scripts\python.exe -m pip install -r requirements.txt

자세한 내용은 v1\README_KO.txt, v2\README_KO.txt 를 보세요.
v2는 분석할 때 도면을 AI 서비스로 전송합니다. 고객사 도면 반출 규정을 먼저 확인하세요.
