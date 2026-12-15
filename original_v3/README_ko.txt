BP BOM 분석 v3 — v2 ROI 보호 + 메인프레임 중복 제거 + 가장자리 추가 검출

실행: python run.py "원본PDF경로" --detect-only
전체 결과: python run.py "원본PDF경로"
Windows 폰트: --font "C:\Windows\Fonts\arialbd.ttf"
필요: pymupdf, opencv-python, numpy, pillow, artifact_tool(엑셀 생성). 기존 artifact_tool 의존성 유지; Windows 설치 미검증.
run.py는 새 출력 폴더를 만들고 원본 22페이지 PDF SHA256 검증. 페이지별 ROI/축척/수동 좌표가 남아 있어 다른 PDF에는 지원하지 않음.

변경 사항:
- v2 roi_guard.py 및 ex.py 선 굵기 필터, 기존 내부 검출은 그대로 유지.
- 기존 body/rim의 페이지와 좌표가 정확히 같을 때 rim만 본체 비고로 통합. 본체 원판 분할 및 용접 여부는 미확정.
- edge_detector.py: 연결된 본체의 외벽 기준선을 찾고 4개 방향의 작은 닫힌 사각형 세포 중 외벽 바깥으로 돌출된 형상 탐색. 기존 부품과 겹치면 제외. 기존 광역 측면 검토 후보는 양쪽 돌출부를 모두 찾았을 때 비고로 이동. 신규 후보는 독립 품목 여부 확인 필요이며 수량은 위치 개수. 외벽 안쪽 홈, 닫히지 않은 형상, 투영에 나타나지 않는 부품은 완전하게 검출하지 못함.
- 기존 부품번호 유지(B 등 공백 가능). 신규 유형 뒤에 추가.
- 15개 일반 평면도 자동 측면 스캔. 4개 복잡한 수동 도면은 기존 좌표 유지. geometry_mask.png(자동 분석), roi_audit.json, edge_audit.json, frame_audit.json, candidate_snapshot.json 제공.
- regression.py: python regression.py V2_candidate_snapshot.json V3_candidate_snapshot.json report.csv. 기존 유형·수량·규격·위치 비교(의도적인 rim 및 광역 edge 비고 이동 제외).
- 19개 도면 회귀 테스트 통과, 19개 동일 좌표 rim 제거, 5개 도면에 좌우 돌출 후보 각 2개 추가. 모든 신규 후보는 실물 독립부품 여부 확인 필요. 003454 홈 4개는 재검출되지 않음.
