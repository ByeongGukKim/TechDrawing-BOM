"""Vector PDF books for drawing review and cross-drawing comparison."""
from collections import defaultdict

import pymupdf as fitz

NAVY = (.08,.17,.28)
TEAL = (.02,.39,.40)
MUTED = (.25,.34,.44)
WHITE = (1,1,1)


def place(page, region, path):
    with fitz.open(path) as source:
        page.show_pdf_page(region, source, 0)


def add_sheet(book, toc, path, title, *, level=2):
    """Retain the original sheet's dimensions and vector content."""
    toc.append([level,title,len(book)+1])
    with fitz.open(path) as source:
        book.insert_pdf(source)


def save(book, toc, path):
    if toc:
        book.set_toc(toc)
        book.save(path,garbage=4,deflate=True)


def individual_parts(groups, excluded):
    """Continue the comparison book numbering without changing group totals."""
    start = max((int(g["id"][1:]) for g in groups), default=0) + 1
    ordered = sorted(excluded, key=lambda i: (i["code"], len(i["label"]), i["label"]))
    for number, item in enumerate(ordered, start):
        yield f"P{number:03d}", item


def part_index(data):
    items, refs = {}, {}
    for ref,item in individual_parts(data.get('groups',[]),data.get('excluded',[])):
        key = item['code'],item['label']
        items[key] = item
        refs[key] = ref
    for group in data.get('groups',[]):
        for n,variant in enumerate(group['variants'],1):
            for item in variant['items']:
                key=item['code'],item['label']
                items[key]=item
                refs[key]=f"{group['id']}-{n}"
    return items, refs


def review_book(root, data):
    """For each drawing, include all source pages, location maps and one crop per row."""
    by_code=defaultdict(list)
    for row in data['rows']:
        by_code[row[0]].append(row)
    reports = root/'reports'
    reports.mkdir(exist_ok=True)
    items, refs = part_index(data)
    for doc in data['docs']:
        with fitz.open() as book:
            toc=[]
            code,_,pages=doc[:3]
            numbers=[int(n) for n in str(pages).split(',')]
            folder=root/code
            toc.append([1,code,len(book)+1])
            # Original and general detectors use different default source pages.
            # The only page without a numbered file is stored as full_page.pdf.
            sources={n:folder/f'full_page_p{n:02d}.pdf' for n in numbers}
            missing=[n for n,path in sources.items() if not path.is_file()]
            if len(missing)!=1:
                raise ValueError(f"{code} 원본 도면 파일과 페이지 구성이 일치하지 않습니다.")
            sources[missing[0]]=folder/'full_page.pdf'
            for n,path in sources.items():
                add_sheet(book,toc,path,f"전체 도면 · p. {n}")
            add_sheet(book,toc,root/doc[7],f"부품 위치도 · p. {doc[6]}")
            for n in numbers:
                extra=folder/f'detect_map_p{n:02d}.pdf'
                if n!=doc[6] and extra.is_file():
                    add_sheet(book,toc,extra,f"부품 위치도 · p. {n}")
            # Keep each extracted PDF intact for CAD import. Put all labels in the outline.
            for row in by_code[code]:
                label = row[2]
                key = code, label
                size = items.get(key, {}).get("size")
                spec = f"{size} mm" if size else str(row[4])
                qty = f"{row[5]}개" if isinstance(row[5], int) else "수량 미확정"
                title = f"부품 {label}" + (f"  /  {refs[key]}" if key in refs else "")
                add_sheet(book, toc, root/row[7], f"{title}    {spec}    {qty}")
            save(book,toc,reports/f'{code}.pdf')


def comparison_page(book, group, primary, primary_page, continuation):
    page = book.new_page(width=595, height=842)
    page.draw_rect((0, 0, 595, 66), color=None, fill=NAVY)
    page.insert_text((22, 28), "BOM   /   " + group["id"], fontname="hebo", fontsize=15, color=WHITE)
    page.insert_text((22, 50), group["size"] + " mm", fontname="korea", fontsize=11, color=WHITE)
    summary = f"도면 {group['drawings']}개    형상 합계 {group['total']}개"
    page.insert_text((309, 28), summary, fontname="korea", fontsize=12, color=WHITE)
    quality = "축척 환산 포함" if group["estimated"] else "기재 치수 일치"
    detail = "비교 부품 계속" if continuation else quality
    page.insert_text((309, 50), f"{detail}    가공 구분 {len(group['variants'])}종",
                     fontname="korea", fontsize=10, color=(.77,.91,.93))
    ref, variant, item = primary
    page.draw_rect((22, 79, 573, 135), color=None, fill=(.93,.97,.97))
    page.insert_text((32, 96), f"대표 부품   ·   {primary_page}쪽", fontname="korea", fontsize=10, color=TEAL)
    page.insert_text((225, 96), f"{item['code']} / {item['label']}     {item['qty']} EA",
                     fontname="hebo", fontsize=10, color=NAVY)
    info = f"{ref}    {item['size']} mm    가공 소계 {variant['total']}개    {variant['note']}"
    page.insert_textbox((32, 104, 562, 134), info, fontname="korea", fontsize=9, color=MUTED)
    page.insert_text((22, 155), "비교 부품", fontname="korea", fontsize=10, color=TEAL)
    page.insert_text((22, 809), "가공 소계는 형상 합계에 포함됩니다. 같은 구분 번호의 소계는 한 번만 계산하세요.",
                     fontname="korea", fontsize=9, color=MUTED)
    page.insert_text((22, 825), "약 표시는 축척 환산값입니다. 재질과 가공 조건은 원본에서 확인하세요.",
                     fontname="korea", fontsize=9, color=MUTED)
    page.insert_text((555, 825), str(len(book)), fontname="hebo", fontsize=10, color=NAVY)
    return page


def comparison_tile(page, root, rect, entry):
    ref, variant, item = entry
    x, y, right, bottom = rect
    page.draw_rect(rect, color=(.78,.84,.88), width=.6)
    title = f"{item['code']}    /    {item['label']}"
    page.insert_text((x+8, y+17), title, fontname="hebo", fontsize=9, color=NAVY)
    qty = f"{item['qty']} EA"
    page.insert_text((right-9-fitz.get_text_length(qty, fontname="hebo", fontsize=9), y+17),
                     qty, fontname="hebo", fontsize=9, color=TEAL)
    place(page, fitz.Rect(x+9, y+30, right-9, bottom-66), root/item["path"])
    page.draw_line((x+8, bottom-59), (right-8, bottom-59), color=(.87,.9,.92), width=.6)
    page.insert_text((x+9, bottom-45), item["size"]+" mm", fontname="korea", fontsize=9, color=NAVY)
    page.insert_text((x+9, bottom-30), f"{ref}   가공 소계 {variant['total']}개",
                     fontname="korea", fontsize=9, color=TEAL)
    page.insert_textbox((x+9, bottom-25, right-9, bottom-1), variant["note"],
                        fontname="korea", fontsize=8, color=MUTED)


def comparison_group(book, toc, root, group):
    entries = [(f"{group['id']}-{n}", variant, item)
               for n, variant in enumerate(group["variants"], 1) for item in variant["items"]]
    # Prefer directly dimensioned parts in the group's orientation, then the largest quantity.
    def priority(index):
        item = entries[index][2]
        return (bool(item.get("estimated")), bool(item.get("rotation")), -item["qty"])

    primary = entries.pop(min(range(len(entries)), key=priority))
    _, _, item = primary
    primary_page = len(book) + 1
    title = (f"{group['id']}    대표    {item['code']} / {item['label']}    "
             f"{group['size']} mm    합계 {group['total']}개")
    add_sheet(book, toc, root / item["path"], title, level=1)

    if entries:
        toc.append([2, f"{group['id']} 비교 부품", len(book)+1])
    for start in range(0, len(entries), 6):
        page = comparison_page(book, group, primary, primary_page, continuation=start > 0)
        batch = entries[start:start+6]
        top = 165
        columns = min(len(batch), 3)
        rows = (len(batch)+columns-1)//columns
        width = (551 - 9*(columns-1))/columns
        height = (789 - top - 9*(rows-1))/rows
        for index, entry in enumerate(batch):
            x = 22 + (index % columns)*(width+9)
            y = top + (index // columns)*(height+9)
            comparison_tile(page, root, (x, y, x+width, y+height), entry)


def common_book(root, groups, excluded=()):
    """Keep each representative and individual part as a standalone, unmodified PDF page."""
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    with fitz.open() as book:
        toc = []
        for group in groups:
            comparison_group(book, toc, root, group)

        for ref, item in individual_parts(groups, excluded):
            size = item["size"] + " mm" if item.get("size") else "규격 미확인"
            qty = f"{item['qty']}개" if isinstance(item["qty"], int) else "수량 미확정"
            title = f"{ref}    개별    {item['code']} / {item['label']}    {size}    {qty}"
            if item.get("note"):
                title += f"    {item['note']}"
            add_sheet(book, toc, root / item["path"], title, level=1)
        save(book, toc, reports / "BOM_common.pdf")
