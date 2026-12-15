"""Plain two-sheet workbook and complete PDF/ZIP export."""
import collections
import json
import zipfile
from pathlib import Path
from unicodedata import east_asian_width

from openpyxl import Workbook
from openpyxl.utils import get_column_letter
from original_v3.bom_progress import report


def write_workbook(path, data):
    book = Workbook()
    common = book.active
    common.title = "공통 구성품"
    common.append(["공통번호", "규격(mm)", "도면 수", "총수량(EA)", "가공별 수량"])
    parts = book.create_sheet("도면별 구성품")
    parts.append(["도면번호", "품명", "부품번호", "부품명", "규격(mm)", "가공 지시", "수량(EA)", "공통번호"])

    membership = {}
    items = {(i["code"], i["label"]): i for i in data.get("excluded", [])}
    for group in data.get("groups", []):
        breakdown = []
        for variant in group["variants"]:
            breakdown.append(f"{variant['note']} ({variant['total']}개)")
            for item in variant["items"]:
                key = item["code"], item["label"]
                membership[key] = group["id"]
                items[key] = item
        size = group["size"]
        if group["estimated"] and "약" not in size:
            size += " (환산 포함)"
        common.append([group["id"], size, group["drawings"], group["total"], " / ".join(breakdown)])

    for code, name, label, kind, spec, qty, *_ in data["rows"]:
        key = code, label
        item = items.get(key, {})
        parts.append([code, name, label, kind, item.get("size") or spec,
                      item.get("note") or None, qty, membership.get(key)])

    for sheet in book:
        sheet.freeze_panes = "A2"
        if sheet.max_row > 1:
            sheet.auto_filter.ref = sheet.dimensions
        for index, column in enumerate(sheet.columns, 1):
            width = 0
            for cell in column:
                if isinstance(cell.value, str):
                    cell.data_type = "s"  # PDF labels are literal text, never formulas.
                width = max(width, sum(2 if east_asian_width(c) in "WF" else 1 for c in str(cell.value or "")))
            sheet.column_dimensions[get_column_letter(index)].width = min(100, width + 5)
    book.save(path)


def export(root,experimental=False,pdf=None):
 root=Path(root)
 j=json.loads((root/'bom_data.json').read_text(encoding='utf-8'))
 if pdf:
  from dimensions import measure
  from part_groups import save_groups
  from review_book import review_book, common_book
  profiles={}
  j['dimensions']=measure(root,pdf,j,profiles)
  report(88,'도면 간 치수와 형상 비교')
  save_groups(root,j,profiles)
  report(89,'공통 부품 및 통합 PDF 작성')
  common_book(root,j['groups'])
  review_book(root,j)
 elif (root/'part_groups.json').exists():
  j.update(json.loads((root/'part_groups.json').read_text(encoding='utf8')))
 report(90,'Excel 작성')
 count=collections.Counter((x[0],x[1]) for x in j['placements'])
 assert all(count[r[0],r[2]]==r[10] and (not isinstance(r[5],int) or r[5]==r[10]) and (root/r[7]).is_file() for r in j['rows'])
 assert all((root/r[7]).is_file() for r in j['docs']) and all((root/r[3]).is_file() for r in j['details'])
 write_workbook(root/'BOM_통합분석.xlsx', j)
 out=root.with_suffix('.zip')
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  files=sorted(p for p in root.rglob('*') if p.is_file())
  for done,p in enumerate(files):
   if done%max(1,len(files)//50)==0:
    report(91+5*done/len(files),'ZIP 압축',f'파일 {done}/{len(files)} 완료')
   z.write(p,p.relative_to(root))
 report(96,'ZIP 무결성 검사')
 with zipfile.ZipFile(out) as z:assert z.testzip() is None
 return out
