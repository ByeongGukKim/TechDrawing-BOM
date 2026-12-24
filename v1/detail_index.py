"""Match dimension text to closed vector rectangles at printed view scales."""
from collections import defaultdict
import re
import pymupdf as fitz


def point_key(p):
    return tuple(round(v, 2) for v in p)


class DetailIndex:
    def __init__(self, page, paths):
        self.arrows = {}
        self.labels = None
        self.dots = []
        self.scales = set()
        self.instructions = []
        self.leaders = []
        self.segments = defaultdict(list)
        horizontal = defaultdict(set)
        vertical = set()
        underlines = []
        diagonals = []
        for path in paths:
            if path.get("fill") is not None:
                r=path["rect"]
                if len(path["items"])>=4 and 1<r.width<3 and abs(r.height-r.width)<.2:
                    self.dots.append((r.tl+r.br)*.5)
                continue
            weight = round(path.get("width") or 0, 3)
            for kind, *pts in path["items"]:
                if kind != "l":
                    continue
                (x,y),(u,v) = map(point_key,pts)
                if y==v and x!=u:
                    left,right=sorted((x,u))
                    if right-left>3:
                        horizontal[left,right,weight].add(y)
                        self.segments[1,round(y)].append((y,left,right))
                    if right-left>16:
                        underlines.append((left,right,y))
                elif x==u and y!=v:
                    top,bottom=sorted((y,v))
                    vertical.add((x,top,bottom,weight))
                    self.segments[0,round(x)].append((x,top,bottom))
                elif abs(x-u)>1 and abs(y-v)>1:
                    diagonals.append(((x,y),(u,v)))
        self.boxes = []
        for (x,u,weight),levels in horizontal.items():
            for y in levels:
                for v in levels:
                    if v-y>3 and (x,y,v,weight) in vertical and (u,y,v,weight) in vertical:
                        self.boxes.append(fitz.Rect(x,y,u,v))
        for block in page.get_text("dict",flags=0)["blocks"]:
            for line in block.get("lines",[]):
                t="".join(s["text"] for s in line["spans"]).strip()
                scale=re.search(r"(?:SCALE|축척)\s*:?\s*([1-9]\d*)[/:]([1-9]\d*)",t,re.I)
                if scale:
                    self.scales.add(round(int(scale[1])/int(scale[2])*72/25.4,5))
                if not re.search(r"\bTAP\b|\bTHRU\b|\bC/B\b|\bDP\s*\d",t,re.I):
                    continue
                rect=fitz.Rect(line["bbox"])
                self.instructions.append(t)
                for left,right,y in underlines:
                    if abs(y-rect.y1)>1.5 or left>rect.x0+2 or right<rect.x1-2:
                        continue
                    for pair in diagonals:
                        for (x0,y0),(x1,y1) in (pair,pair[::-1]):
                            if abs(y0-y)>.15 or min(abs(left-x0),abs(right-x0))>.15:
                                continue
                            direction=fitz.Point(x1-x0,y1-y0)
                            tip=fitz.Point(x1,y1)+direction*(5.67/abs(direction))
                            self.leaders.append((tip,t,rect))

    def notes(self,box):
        return [(t,r) for tip,t,r in self.leaders if tip in box]

    def supported(self,axis,pos,level,box):
        # A shared witness line may continue past this part or have a gap.
        other=1-axis
        for key in range(round(pos)-1,round(pos)+2):
            for u,lo,hi in self.segments[axis,key]:
                if abs(u-pos)>.2:
                    continue
                for edge in (box[other],box[other+2]):
                    if lo<=min(edge,level)+3 and hi>=max(edge,level)-3:
                        return True
        return False

    def annotation(self,box,axis,scale,mark_type):
        start,end=box[axis],box[axis+2]
        expected=(end-start)/scale
        matches=[]
        for (i,level),tips in self.arrows.items():
            if axis!=i:
                continue
            count=sum(any(abs(t-pos)<.2 for t in tips) for pos in (start,end))
            if not count:
                continue
            if count==1:
                count=sum(any(abs(t-pos)<.2 for t in tips) or
                          any(abs(dot[i]-pos)<.2 and abs(dot[1-i]-level)<.2 for dot in self.dots)
                          for pos in (start,end))
            support=sum(self.supported(i,pos,level,box) for pos in (start,end))
            if count+support<3:
                continue
            for mid,edge,text,rect in self.labels[i]:
                if abs(float(text)-expected)>min(.6,.025*expected) or not -2<=level-edge<=5:
                    continue
                # Small dimensions have the text outside the arrow tips.
                outside=max(start-mid,mid-end,0)
                if outside>35 or (outside>2 and count<2):
                    continue
                distance=min(abs(level-box[1-i]),abs(level-box[3-i]))
                score=(count+support,-outside,-distance)
                matches.append((score,mark_type(i,start,end,level,text,rect,())))
        return max(matches,key=lambda m:m[0])[1] if matches else None

    def find(self,size,mark_type):
        best=None
        for scale in sorted(self.scales):
            for box in self.boxes:
                if any(abs(span/scale-expect)>1.5 for span,expect in zip((box.width,box.height),size)):
                    continue
                hits=[self.annotation(box,i,scale,mark_type) for i in (0,1)]
                hits=[m for m in hits if m]
                if hits:
                    score=(len(hits),bool(self.notes(box)))
                    if best is None or score>best[0]:
                        best=(score,box,hits)
        if best:
            return best[1:]
