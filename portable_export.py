"""Local Excel/ZIP exporter. The detector and its JSON are not modified."""
import collections,json,zipfile
from pathlib import Path
from original_v3.bom_progress import report
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.table import Table, TableStyleInfo

HEADERS=[
 ('도면별 요약',['도면번호','품명','PDF 페이지','후보 유형 수','수량 집계(EA)','수량 미확정 유형','대표 평면 페이지','위치 이미지 경로','비고'],'docs',[23,25,14,15,17,19,18,45,48]),
 ('BOM 후보',['도면번호','품명','부품번호','세부 부품명(임시)','규격(mm)','수량(EA)','참조 위치','이미지 파일 경로','비고 및 확인 필요 사항','검출 상태','표시 위치 수','표시 색상','검토 상태','확정 품명','확정 품목코드'],'rows',[23,25,10,29,38,15,38,40,50,19,14,14,15,25,23]),
 ('위치 검증',['도면번호','부품번호','위치 ID','PDF 페이지','x0(pt)','y0(pt)','x1(pt)','y1(pt)','위치 구분','표시 색상'],'placements',[23,12,14,14,14,14,14,14,29,15]),
 ('상세 단면 색인',['도면번호','PDF 페이지','라벨 및 용접 지시 원문','확대 이미지 경로','비고'],'details',[23,14,55,50,48])]
def export(root,experimental=False,pdf=None):
 root=Path(root); j=json.loads((root/'bom_data.json').read_text(encoding='utf-8')); wb=Workbook(); ws=wb.active;ws.title='사용 안내'
 ws.append(['항목','설명']);ws.append(['분석 방식','신규 도면 후보 분석. 접촉 형상 분리 및 상세도 대응은 검토 필요.' if experimental else '원본 v3 검출 데이터와 기재 치수 검토 후보.']);ws.append(['주의','숫자 수량은 후보 위치 수. 가공홀/별도 부품 및 규격은 검토 필요. 확정 BOM 아님.']);ws.append(['이미지','ZIP 해제 폴더 기준 상대경로']);ws.column_dimensions['A'].width=24;ws.column_dimensions['B'].width=100
 sheets=list(HEADERS)
 if pdf:
  from dimensions import measure
  from part_groups import save_groups
  profiles={}
  j['dimensions']=measure(root,pdf,j,profiles)
  report(88,'도면 간 치수와 형상 비교')
  save_groups(root,j,profiles)
  sheets[0:0]=[
   ('공통 부품 총집계',['그룹','치수(mm)','치수 근거','도면 수','형상 합계(EA)','가공 구분 수'],'totals',[12,26,18,12,19,18]),
   ('가공별 소계',['그룹','구분','치수(mm)','가공 지시 후보','소계(EA)','도면별 구성'],'variants',[12,14,26,38,14,110]),
   ('공통 부품 출처',['그룹','구분','가공 지시 후보','도면번호','품명','부품','원래 방향 치수(mm)','수량(EA)','비교 회전(°)','부품 PDF'],'sources',[12,14,40,23,26,10,26,12,17,45]),
   ('집계 제외',['도면번호','부품','치수(mm)','수량','제외 사유','부품 PDF'],'separate',[24,12,26,12,38,48])]
  ws.append(['공통 부품','같은 대표 형상과 치수로 묶은 검토 후보입니다. 가공별 소계는 형상 합계에 이미 포함됩니다. 재질과 두께는 별도 확인하세요.'])
  ws.append(['비교 방법','기재 치수가 서로 다르면 분리합니다. 약 표시는 축척 환산값이며 최대 1.5 mm 이내로 비교합니다. 수량 미확정은 합산에서 제외합니다.'])
  sheets.append(('기재 치수',['도면번호','부품번호','PDF 페이지','가로 원문','세로 원문','대응 위치 또는 검토 후보','치수 PDF 경로','지시선 연결 가공 문구(후보)'],'dimensions',[24,12,14,16,16,28,50,40]))
  sheets.append(('가공 지시 색인',['도면번호','PDF 페이지','가공 문구 원문'],'instructions',[24,14,60]))
  ws.append(['기재 치수','PDF 문자와 치수선에서 읽은 값입니다. 동일 크기 형상 후보는 부품 일치 여부를 원본에서 확인하세요. 빈칸은 미확인입니다.'])
  from review_book import review_book, common_book
  report(89,'공통 부품 및 통합 PDF 작성')
  common_book(root,j['groups'])
  review_book(root,j)
 report(90,'Excel 작성')
 for index,(name,headers,key,widths) in enumerate(sheets):
  s=wb.create_sheet(name);s.append(headers)
  for row in j[key]:s.append(list(row)+(['미검토','',''] if key=='rows' else []))
  for i,w in enumerate(widths,1):s.column_dimensions[get_column_letter(i)].width=w
  if s.max_row>1:
   t=Table(displayName=f'BOMTable{index}',ref=s.dimensions);t.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True);s.add_table(t)
  if key in ('rows','docs','details','dimensions','sources','separate'):
   col={'rows':8,'docs':8,'details':4,'dimensions':7,'sources':10,'separate':6}[key]
   for i in range(2,s.max_row+1):
    cell=s.cell(i,col)
    cell.hyperlink=cell.value
    cell.style='Hyperlink'
  if key=='rows':
   dv=DataValidation(type='list',formula1='"미검토,확정,수정 필요,제외"');s.add_data_validation(dv)
   if s.max_row>1:dv.add(f'M2:M{s.max_row}')
   for i,r in enumerate(j[key],2):
    s.cell(i,12).fill=PatternFill('solid',fgColor=r[11].lstrip('#'));s.cell(i,12).font=Font(color='FFFFFF')
    if not isinstance(r[5],int):s.cell(i,6).fill=PatternFill('solid',fgColor='FFF2CC')
 for s in wb:
  s.freeze_panes='A2';s.row_dimensions[1].height=30
  for c in s[1]:c.fill=PatternFill('solid',fgColor='183153');c.font=Font(bold=True,color='FFFFFF');c.alignment=Alignment(vertical='center',wrap_text=True)
  for cells in s.iter_rows(min_row=2):
   s.row_dimensions[cells[0].row].height=40 if s.title in ('사용 안내','BOM 후보','상세 단면 색인') else 24
   for c in cells:c.alignment=Alignment(vertical='center',wrap_text=True)
 count=collections.Counter((x[0],x[1]) for x in j['placements'])
 assert all(count[r[0],r[2]]==r[10] and (not isinstance(r[5],int) or r[5]==r[10]) and (root/r[7]).is_file() for r in j['rows'])
 assert all((root/r[7]).is_file() for r in j['docs']) and all((root/r[3]).is_file() for r in j['details'])
 wb.save(root/'BOM_통합분석.xlsx');out=root.with_suffix('.zip')
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  files=sorted(p for p in root.rglob('*') if p.is_file())
  for done,p in enumerate(files):
   if done%max(1,len(files)//50)==0:
    report(91+5*done/len(files),'ZIP 압축',f'파일 {done}/{len(files)} 완료')
   z.write(p,p.relative_to(root))
 report(96,'ZIP 무결성 검사')
 with zipfile.ZipFile(out) as z:assert z.testzip() is None
 return out
