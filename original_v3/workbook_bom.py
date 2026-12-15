import json,collections,os,zipfile,pathlib
from artifact_tool import Workbook,SpreadsheetFile
root=pathlib.Path(os.environ.get('BOM_OUTPUT','/mnt/data/BOM_review_v3'));j=json.load(open(root/'bom_data.json'));wb=Workbook.create()
# Build overview, candidate list, placement audit, source evidence list.
styles={'fill':'#183153','font':{'bold':True,'color':'#FFFFFF','size':11},'horizontal_alignment':'center','vertical_alignment':'center','wrap_text':True,'row_height':30}
def sheet(name,headers,data,widths,rowheight=34,table_name=None):
 s=wb.worksheets.add(name);n=len(data)+1;m=len(headers);r=s.get_range_by_indexes(0,0,n,m);r.values=[headers]+data;r.format.font.name='Arial';r.format.font.size=10;r.format.vertical_alignment='center';r.format.wrap_text=True;r.format.row_height=rowheight
 for idx,w in enumerate(widths):s.get_range_by_indexes(0,idx,n,1).format.column_width=w
 if table_name:
  table=s.tables.add(s.get_range_by_indexes(0,0,n,m),True,table_name)
 s.get_range_by_indexes(0,0,1,m).format=styles;s.freeze_panes.freeze_rows(1)
 return s
notes=[['분석 대상','병합 PDF 22페이지 / 실제 도면번호 19개'],['결과의 성격','품목코드 부여 전 검토용 후보. 부품별 실물 분할 및 용접 여부는 미확정. 숫자 수량은 표시 위치 개수이며 확정 BOM이 아님.'],['분석 방식','15개 일반 LEAK PLATE: 원본 PDF 외곽선 벡터 분리 및 OpenCV 연결요소 검출·접촉 형상 분리. CB 계열: 원본의 평면·상세·단면 직접 검토 및 위치 표시.'],['규격 기준','도면에 적힌 숫자만 규격에 기재. 미확정 부분은 별도 확인. 동일 평면 외형인 경우라도 탭 깊이/높이가 다르면 품목코드 분리 필요.'],['수량 기준','수량(EA)은 1개 BP 품목당 후보 위치 개수. 도면 표제란 제작수량(QTY)과 구분. 미확정 수량은 총계에서 제외.'],['위치 대조','A01, A02 등은 각 유형의 위치 번호. ? 표시는 실제 부품 수 미확정. 동일 도면의 다른 페이지/투영은 참조용이며 중복 계상하지 않음.'],['대표 이미지','각 도면번호 폴더 A.jpg, B.jpg 등은 원본 PDF에서 자른 대표 영역. 이미지 경로는 ZIP 압축해제 폴더 기준 상대경로.'],['상세도/단면도','각 페이지의 4분할 확대 JPG 및 상세·단면 라벨/용접 문구 색인을 제공. 자동 색인은 세부 부품에 대한 완전한 대응 검증을 의미하지 않음.'],['검증','수량이 숫자인 모든 행은 위치 기록 개수와 일치; 모든 대표 이미지 경로 존재 확인. 시각적 완전성/모든 상세도 부품의 대응은 검토 필요.'],['우선 검토','외곽 테두리/판재 분할, 좌우 측면, 가공홀과 원형 파이프 구분, 동일 외형의 탭 깊이·높이, 상세도에만 나타나는 부품 및 복합 용접품의 분할.']]
notes.extend([['v3 본체 중복','같은 페이지·동일 좌표인 rim은 본체 비고에 통합. 별도 접합/분할 여부 미확정. 기존 부품번호 유지로 B 등 번호 공백이 있을 수 있음.'],['v3 가장자리 검출','자동 분석 15개 도면에서 외벽 돌출 연결 형상 추가 검출. 후보 위치 수이며 독립부품 확정 아님. 수동 분석 4개는 유지. edge_audit.json / geometry_mask.png 참고.'],['ROI','v2 조건부 확장 유지. roi_audit.json 참고.']]);sheet('사용 안내',['항목','설명'],notes,[24,100],48)
s=sheet('도면별 요약',['도면번호','품명','PDF 페이지','후보 유형 수','수량 집계(EA)','수량 미확정 유형','대표 평면 페이지','위치 이미지 경로','비고'],j['docs'],[23,25,14,15,17,19,18,50,48],40,'DrawingSummary')
# Candidate data with extra user review fields.
rs=[r+['미검토','',''] for r in j['rows']]
s=sheet('BOM 후보',['도면번호','품명','부품번호','세부 부품명(임시)','규격(mm)','수량(EA)','참조 위치','이미지 파일 경로','비고 및 확인 필요 사항','검출 상태','표시 위치 수','표시 색상','검토 상태','확정 품명','확정 품목코드'],rs,[23,25,10,29,42,15,45,45,58,19,14,14,15,25,23],48,'BOMCandidates')
for i,r in enumerate(j['rows'],2):
 cell=s.get_range(f'L{i}');cell.format.fill=r[11];cell.format.font.color='#FFFFFF'
 if not isinstance(r[5],int):s.get_range(f'F{i}').format.fill='#FFF2CC'
 if '미확정' in r[4]:s.get_range(f'E{i}').format.font.color='#92400E'
s.get_range(f'M2:M{len(rs)+1}').data_validation={'rule':{'type':'list','values':['미검토','확정','수정 필요','제외']}}
# append actual placement count as separate audit sheet (one row per mark)
sheet('위치 검증',['도면번호','부품번호','위치 ID','PDF 페이지','x0(pt)','y0(pt)','x1(pt)','y1(pt)','위치 구분','표시 색상'],j['placements'],[23,12,14,14,14,14,14,14,29,15],23,'PlacementAudit')
sheet('상세 단면 색인',['도면번호','PDF 페이지','라벨 및 용접 지시 원문','확대 이미지 경로','비고'],j['details'],[23,14,65,55,60],45,'DetailIndex')
# independent audit checks all file paths and candidate counts.
ct=collections.Counter((x[0],x[1]) for x in j['placements']);assert all(ct[(r[0],r[2])]==r[10] and (not isinstance(r[5],int) or r[5]==r[10]) for r in j['rows']);assert all((root/r[7]).is_file() for r in j['rows']);assert all((root/r[3]).is_file() for r in j['details']);assert len(j['docs'])==19;assert all((root/r[7]).is_file() for r in j['docs'])
print(wb.inspect({'kind':'table','range':'BOM 후보!A1:G4','include':'values','table_max_rows':4,'table_max_cols':7}).ndjson)
SpreadsheetFile.export_xlsx(wb).save(str(root/'BOM_통합분석.xlsx'))
# verify xlsx zip structure and package all folder data.
with zipfile.ZipFile(root/'BOM_통합분석.xlsx') as x:assert x.testzip() is None
out=root.with_suffix('.zip')
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for f in sorted(root.rglob('*')):
  if f.is_file():z.write(f,f.relative_to(root))
with zipfile.ZipFile(out) as z:print('ZIP',len(z.namelist()),'files',out.stat().st_size);assert z.testzip() is None
