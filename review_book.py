"""Vector review book assembled from the same PDFs referenced in Excel."""
import pymupdf as fitz


def place(page, region, path):
    with fitz.open(path) as source:
        page.show_pdf_page(region, source, 0)


def review_book(root, data):
    evidence = {(r[0], r[1]): r for r in data["dimensions"]}
    navy = (.09,.19,.33)
    blue = (.05,.32,.58)
    with fitz.open() as book:
        toc = []
        for doc in data['docs']:
            code, name, pages = doc[:3]
            sheet = book.new_page(width=842, height=595)
            toc.append([1,code,len(book)])
            sheet.insert_text((26,34),code,fontsize=17,fontname='hebo',color=navy)
            sheet.insert_textbox((230,17,816,48),name,fontsize=13,fontname='korea',color=navy)
            place(sheet,fitz.Rect(24,55,818,552),root/doc[7])
            sheet.insert_text((26,574),f'PDF p. {pages}    |    후보 위치도 · 실제 부품과 수량은 원본에서 확인하세요.',fontname='korea',fontsize=10,color=navy)
            for r in data['rows']:
                if r[0]!=code:
                    continue
                label = r[2]
                sheet = book.new_page(width=842,height=595)
                toc.append([2,label,len(book)])
                sheet.insert_text((24,34),f"{code}    /    {label}",fontsize=18,fontname='hebo',color=navy)
                sheet.insert_text((310,33),f"{r[3]}   |   수량 후보 {r[5]}",fontsize=12,fontname='korea',color=navy)
                sheet.draw_line((24,49),(818,49),color=navy,width=1)
                sheet.insert_text((24,75),"검출 위치 발췌",fontsize=12,fontname='korea',color=blue)
                place(sheet,fitz.Rect(24,95,323,465),root/r[7])
                mark=evidence.get((code,label))
                if mark:
                    _,_,n,w,h,source,path,note=mark
                    sheet.insert_text((347,75),f"기재 치수    가로 {w or '미확인'}    세로 {h or '미확인'}    |    PDF p. {n}",fontsize=12,fontname='korea',color=blue)
                    place(sheet,fitz.Rect(347,95,818,465),root/path)
                    sheet.insert_textbox((347,475,818,515),f"{source}  {note}",fontsize=10,fontname='korea',color=navy)
                else:
                    sheet.insert_text((347,75),"연결된 치수 없음 · 원본 확인 필요",fontname='korea',fontsize=12,color=blue)
                sheet.draw_line((24,518),(818,518),color=navy,width=.5)
                sheet.insert_textbox((24,528,818,590),"동일 크기 형상 및 가공 지시선 대응은 검토 후보입니다. "+str(r[8]),fontsize=9,fontname='korea',color=navy)
        if toc:
            book.set_toc(toc)
            book.save(root/'BOM_review.pdf',garbage=4,deflate=True)


def common_book(root, groups):
    """One comparison spread per group, with the original vector views."""
    if not groups:
        return
    navy=(.08,.17,.28)
    teal=(.02,.39,.40)
    muted=(.25,.34,.44)
    with fitz.open() as book:
        toc=[]
        for group in groups:
            entries=[(n,v,i) for n,v in enumerate(group['variants'],1) for i in v['items']]
            heading=f"{group['id']}    {group['size']} mm"
            toc.append([1,heading,len(book)+1])
            for start in range(0,len(entries),6):
                page=book.new_page(width=842,height=595)
                page.draw_rect((0,0,842,70),color=None,fill=navy)
                page.insert_text((25,28),"BOM   /   "+group['id'],fontname='hebo',fontsize=14,color=(1,1,1))
                page.insert_text((24,53),group['size']+' mm',fontname='korea',fontsize=13,color=(1,1,1))
                page.insert_text((396,30),f"도면 {group['drawings']}개    형상 합계 {group['total']}개",fontname='korea',fontsize=14,color=(1,1,1))
                quality="축척 환산 포함" if group['estimated'] else "기재 치수 일치"
                page.insert_text((396,52),quality+"   ·   가공별 소계는 형상 합계에 포함",fontname='korea',fontsize=10,color=(.77,.91,.93))
                for j,(n,variant,item) in enumerate(entries[start:start+6]):
                    x=22+(j%3)*268
                    y=86+(j//3)*227
                    page.draw_rect((x,y,x+260,y+218),color=(.79,.84,.88),width=.6)
                    page.insert_text((x+9,y+17),f"{item['code']}    /    {item['label']}",fontsize=10,fontname='hebo',color=navy)
                    page.insert_text((x+199,y+17),f"{item['qty']} EA",fontsize=10,fontname='hebo',color=teal)
                    place(page,fitz.Rect(x+10,y+27,x+250,y+135),root/item['path'])
                    page.insert_text((x+10,y+150),item['size']+' mm',fontname='korea',fontsize=9,color=muted)
                    page.insert_text((x+10,y+169),f"{group['id']}-{n}    가공 소계 {variant['total']}개",fontname='korea',fontsize=9,color=teal)
                    page.insert_textbox((x+10,y+177,x+250,y+216),variant['note'],fontname='korea',fontsize=8,color=navy)
                page.insert_text((23,560),"대표 형상 비교 후보입니다. 재질, 두께와 가공 조건을 원본에서 확인하세요.",fontname='korea',fontsize=9,color=muted)
                page.insert_text((23,577),"같은 구분 번호의 가공 소계는 중복 합산하지 마세요. 약 표시는 축척 환산값입니다.",fontname='korea',fontsize=9,color=muted)
                page.insert_text((782,575),str(len(book)),fontname='hebo',fontsize=10,color=navy)
        book.set_toc(toc)
        book.save(root/'BOM_common.pdf',garbage=4,deflate=True)
