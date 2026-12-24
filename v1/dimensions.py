"""Read linear dimension annotations from vector CAD PDFs."""
from collections import defaultdict
from original_v3.bom_progress import stage_items
from dataclasses import dataclass
import json
import re
from detail_index import DetailIndex
from original_v3.vector_pdf import save_view
import pymupdf as fitz


@dataclass
class Mark:
    axis: int
    start: float
    end: float
    line: float
    text: str
    rect: fitz.Rect
    origins: tuple

    @property
    def scale(self):
        return (self.end-self.start)/float(self.text)


def read_marks(page, line_counts=None, paths=None, detail=None):
    # Coordinates are expressed along and across the dimension line.
    arrows = defaultdict(set)
    extensions = defaultdict(list)
    for path in (paths if paths is not None else page.get_drawings()):
        items = path['items']
        if len(items)==3 and path.get('fill') is not None and all(i[0]=='l' for i in items):
            points = [i[1] for i in items]
            for axis in (0,1):
                a,b,c = sorted(points, key=lambda p:p[1-axis])
                length = abs(b[axis]-a[axis])
                if (1 < length < 20 and abs(a[axis]-c[axis]) < .1
                    and .12*length < c[1-axis]-a[1-axis] < length):
                    arrows[axis,round(b[1-axis],1)].add(round(b[axis],2))
        for item in items:
            if item[0]!='l':
                continue
            a,b = item[1:]
            for axis in (0,1):
                if abs(a[axis]-b[axis])<.1 and abs(a[1-axis]-b[1-axis])>4:
                    extensions[axis,round(a[axis])].append((a[axis],a[1-axis],b[1-axis],round(path.get('width') or 0,3)))
    labels = [[],[]]
    for block in page.get_text('dict',flags=0)['blocks']:
        for line in block.get('lines',[]):
            text = ''.join(s['text'] for s in line['spans']).strip()
            if not re.fullmatch(r'\d{1,6}(?:\.\d+)?',text) or float(text)==0:
                continue
            axis = int(abs(line['dir'][1])>.99)
            if abs(line['dir'][axis])<.99:
                continue
            r = fitz.Rect(line['bbox'])
            labels[axis].append(((r[axis]+r[axis+2])/2,r[3-axis],text,r))

    def origin(pos):
        hits = []
        for key in range(round(pos)-1,round(pos)+2):
            for u,v,w,width in extensions[axis,key]:
                if abs(u-pos)>.35 or not min(v,w)-.2<=level<=max(v,w)+.2:
                    continue
                if min(abs(v-level),abs(w-level))<=9:
                    if line_counts is not None:
                        line_counts[width] += 1
                    hits.append(max((v,w),key=lambda z:abs(z-level)))
        return hits

    if detail is not None:
        detail.arrows,detail.labels=arrows,labels
    marks = []
    for (axis,level),tips in arrows.items():
        tips = sorted(tips)
        for start,end in zip(tips,tips[1:]):
            origins = (origin(start),origin(end))
            if not all(origins):
                continue
            options = [(abs(mid-(start+end)/2)+abs(edge-level),text,r)
                       for mid,edge,text,r in labels[axis]
                       if -2<=level-edge<=5 and start-2<=mid<=end+2]
            if options:
                _,text,r = min(options,key=lambda v:v[0])
                marks.append(Mark(axis,start,end,level,text,r,origins))
    return marks


def touches(mark, box):
    i = 1-mark.axis
    return all(any(min(abs(v-box[i]),abs(v-box[i+2]))<=3 for v in ends)
               for ends in mark.origins)


def direct(marks, box, scale):
    found = {}
    for m in marks:
        i = m.axis
        if max(abs(m.start-box[i]),abs(m.end-box[i+2]))>1.25 or not touches(m,box):
            continue
        if scale and abs(m.scale-scale)>.04*scale:
            continue
        found.setdefault(i,[]).append(m)
    return [options[0] for options in found.values() if len({m.text for m in options})==1]


def detail_pair(marks, size):
    # Both annotations must project back to the same rectangle at one scale.
    possible = [[m for m in marks if m.axis==i and abs(float(m.text)-size[i])<=1.5]
                for i in (0,1)]
    for x in possible[0]:
        for y in possible[1]:
            if abs(x.scale-y.scale)>.025*x.scale:
                continue
            box = fitz.Rect(x.start,y.start,x.end,y.end)
            if touches(x,box) and touches(y,box):
                return box,[x,y]


def title_scale(page):
 words=page.get_text('words')
 for x,y,X,Y,text,*_ in words:
  if y<page.rect.height*.7 or text.lower().rstrip(':') not in ('scale','축척'):continue
  ratios=[]
  for u,v,_,_,value,*_ in words:
   m=re.fullmatch(r'([1-9]\d*)[/:]([1-9]\d*)',value)
   if m and x-15<=u<=X+30 and y-5<=v<=Y+25:
    ratios.append(int(m[1])/int(m[2]))
  if len(ratios)==1:return ratios[0]
 return None

def measure(root, pdf, data, profiles=None):
    from part_groups import collect_page
    config=root/'drawing_config.json'
    settings={item['primary']:item for item in json.loads(config.read_text(encoding='utf8'))['drawings']} if config.exists() else {}

    rows = []
    instructions = []
    places = defaultdict(list)
    for code,label,loc,page,*values in data['placements']:
        places[code,label].append((page,fitz.Rect(values[:4]),loc))
    with fitz.open(pdf) as doc:
        for code,_,pages,*_ in stage_items(data['docs'],66,88,'기재 치수 연결 및 발췌',label=lambda d:d[0]):
            numbers = [int(n) for n in str(pages).split(',')]
            marks,details={},{}
            for n in numbers:
                page=doc[n-1]
                paths=page.get_drawings()
                details[n]=DetailIndex(page,paths)
                marks[n]=read_marks(page,paths=paths,detail=details[n])
                instructions.extend([code,n,t] for t in details[n].instructions)
                if profiles is not None:
                    cfg=settings.get(n,{})
                    collect_page(profiles,paths,n,places,cfg.get('scale') or title_scale(page),cfg.get('line_width'))
                del paths
            scales = {n:settings.get(n,{}).get('scale') or title_scale(doc[n-1]) for n in numbers}
            for row in data['rows']:
                if row[0]!=code:
                    continue
                label = row[2]
                matches = []
                for n,box,loc in places[code,label]:
                    scale = scales[n]*72/25.4 if scales[n] else None
                    hits = direct(marks[n],box,scale)
                    if hits:
                        matches.append((len(hits),n,box,hits,loc))
                    if len(hits)==2:
                        break
                n,box,_ = places[code,label][0]
                if scales[n] and not any(m[0]==2 for m in matches):
                    scale = scales[n]*72/25.4
                    size = [(v-.33)/scale for v in (box.width,box.height)]
                    for page in numbers:
                        pair = details[page].find(size,Mark)
                        if pair is None or len(pair[1])<2:
                            pair = detail_pair(marks[page],size) or pair
                        if pair:
                            matches.append((2,page,*pair,'동일 크기 형상 후보'))
                            break
                if not matches:
                    continue
                _,n,box,hits,source = max(matches,key=lambda item:item[0])
                clip = fitz.Rect(box)
                for m in hits:
                    clip |= m.rect
                    clip.include_point((m.start,m.line) if not m.axis else (m.line,m.start))
                    clip.include_point((m.end,m.line) if not m.axis else (m.line,m.end))
                notes=details[n].notes(box) if label!='A' else []
                for _,rect in notes:
                    clip |= rect
                page = doc[n-1]
                clip = (clip+(-12,-12,12,12)) & page.rect
                path = f'{code}/{label}_dimensions.pdf'
                save_view(page,root/path,clip)
                values = {m.axis:m.text for m in hits}
                rows.append([code,label,n,values.get(0,''),values.get(1,''),source,path,' · '.join(dict.fromkeys(t for t,_ in notes))])
    data['instructions']=instructions
    (root/'instructions.json').write_text(json.dumps(instructions,ensure_ascii=False,indent=2),encoding='utf8')
    (root/'dimensions.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    return rows
