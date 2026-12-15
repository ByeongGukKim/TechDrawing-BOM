"""Compare representative CAD views across drawings and keep machining variants separate."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import re

import cv2
import numpy as np

SIDE = 160
MIN_SHAPE = .86
ESTIMATE_TOLERANCE = 1.5


@dataclass
class Profile:
    mask: np.ndarray
    holes: list
    estimates: tuple


def profile(paths, box, scale, width=None):
    """Draw only the part strokes, omitting text, leaders and centre lines."""
    x,y,u,v = box
    if u<=x or v<=y:
        return None
    local = []
    weights = Counter()
    for path in paths:
        w = round(path.get('width') or 0, 3)
        if not w or path.get('color') is None:
            continue
        r = path['rect']
        if r.x0<x-.65 or r.x1>u+.65 or r.y0<y-.65 or r.y1>v+.65:
            continue
        local.append((w, path))
        weights[w] += r.width+r.height
    if not local:
        return None
    width = width or weights.most_common(1)[0][0]
    strokes = [p for w,p in local if abs(w-width)<=.035]
    if not strokes:
        return None
    # Fit the tightly bounded vectors, removing rounding from raster detection.
    left=min(a['rect'].x0 for a in strokes)
    top=min(a['rect'].y0 for a in strokes)
    dx=max(a['rect'].x1 for a in strokes)-left
    dy=max(a['rect'].y1 for a in strokes)-top
    if dx<.75*(u-x) or dy<.75*(v-y):
        return None

    def point(p):
        return (round(4+(p[0]-left)*(SIDE-9)/dx),round(4+(p[1]-top)*(SIDE-9)/dy))

    mask=np.zeros((SIDE,SIDE),np.uint8)
    holes=[]
    for path in strokes:
        r=path['rect']
        if (len(path['items'])>=4 and all(i[0]=='c' for i in path['items'])
            and r.width>0 and abs(r.height/r.width-1)<.12 and r.width<.9*min(dx,dy)):
            holes.append(((r.x0+r.width/2-left)/dx,(r.y0+r.height/2-top)/dy,r.width/min(dx,dy)))
        for kind,*pts in path['items']:
            if kind=='l':
                cv2.line(mask,point(pts[0]),point(pts[1]),1,2)
            elif kind=='re':
                cv2.rectangle(mask,point(pts[0].tl),point(pts[0].br),1,2)
            elif kind=='qu':
                q=pts[0]
                cv2.polylines(mask,[np.array([point(p) for p in (q.ul,q.ur,q.lr,q.ll)],np.int32)],True,1,2)
            elif kind=='c':
                t=np.linspace(0,1,12)[:,None]
                a,b,c,d=np.array([point(p) for p in pts])
                curve=(1-t)**3*a+3*t*(1-t)**2*b+3*t*t*(1-t)*c+t**3*d
                cv2.polylines(mask,[np.rint(curve).astype(np.int32)],False,1,2)
    if mask.sum()<120:
        return None
    return Profile(mask,holes,(dx/scale,dy/scale) if scale else (None,None))


def collect_page(profiles, paths, page, places, scale, width):
    for key,positions in places.items():
        n,box,_=positions[0]
        if n==page:
            profiles[key]=profile(paths,box,scale*72/25.4 if scale else None,width)


def compatible_sizes(a,b):
    for (av,aw),(bv,bw) in zip(a,b):
        if aw and bw:
            if av!=bv:
                return False
        elif abs(av-bv)>min(ESTIMATE_TOLERANCE,.10*max(av,bv)):
            return False
    return True


def similar(a,b):
    """Both outlines must cover each other. Hole positions are an independent veto."""
    if len(a.holes)!=len(b.holes):
        return 0
    unused=list(b.holes)
    for x,y,d in a.holes:
        nearest=min(unused,key=lambda h:max(abs(h[0]-x),abs(h[1]-y),abs(h[2]-d)))
        if max(abs(nearest[0]-x),abs(nearest[1]-y))>.035 or abs(nearest[2]-d)>.025:
            return 0
        unused.remove(nearest)
    kernel=np.ones((7,7),np.uint8)
    def coverage(m,n):
        return float((m & cv2.dilate(n,kernel)).sum()/m.sum())
    return min(coverage(a.mask,b.mask),coverage(b.mask,a.mask))


def rotated(p,k):
    holes=p.holes
    for _ in range(k):
        holes=[(y,1-x,d) for x,y,d in holes]
    return Profile(np.rot90(p.mask,k).copy(),holes,p.estimates)


def make_groups(data,profiles):
    marks={(m[0],m[1]):m for m in data['dimensions']}
    candidates=[]
    excluded=[]
    for row in data['rows']:
        code,name,label,kind,_,qty,_,path=row[:8]
        key=(code,label)
        mark=marks.get(key)
        raw=mark[3:5] if mark else ('','')
        role='body' if label=='A' and '본체' in kind else 'edge' if '측면 돌출' in kind else 'part'
        item=dict(role=role,code=code,name=name,label=label,path=path,qty=qty,kind=kind,
                  note=mark[7] if mark and len(mark)>7 else '',evidence=mark[6] if mark else '')
        p=profiles.get(key)
        reason=None
        if not isinstance(qty,int):
            reason='수량 미확정'
        elif p is None:
            reason='대표 형상 부족'
        elif any(not val and not est for val,est in zip(raw,p.estimates)):
            reason='치수와 축척 부족'
        if reason:
            excluded.append(dict(item,reason=reason))
            continue
        axes=tuple((float(v) if v else est,bool(v)) for v,est in zip(raw,p.estimates))
        item['size']=' × '.join(f'{v:g}' if written else f'약 {v:.1f}' for v,written in axes)
        item['estimated']=not all(raw)
        candidates.append((axes,p,item))

    # Complete linkage prevents an estimated value from bridging conflicting dimensions.
    clusters=[]
    for axes,p,item in sorted(candidates,key=lambda t:(t[2]['estimated'],t[2]['code'],t[2]['label'])):
        best=None
        for k in range(4):
            oriented=axes[::-1] if k%2 else axes
            view=None
            for cluster in clusters:
                if item['role']!=cluster[0][2]['role']:
                    continue
                if not all(compatible_sizes(oriented,other[0]) for other in cluster):
                    continue
                if view is None:
                    view=rotated(p,k)
                score=min(similar(view,other[1]) for other in cluster)
                if score>=MIN_SHAPE and (not best or score>best[0]):
                    best=(score,cluster,k,oriented,view)
        if best:
            score,cluster,k,oriented,view=best
            cluster.append((oriented,view,dict(item,rotation=k*90)))
        else:
            clusters.append([(axes,p,dict(item,rotation=0))])

    groups=[]
    for cluster in clusters:
        items=[x[2] for x in cluster]
        drawings=len({x['code'] for x in items})
        if drawings<2:
            excluded.extend(dict(i,reason='다른 도면에 일치 후보 없음') for i in items)
            continue
        size=[]
        for axis in range(2):
            values=[x[0][axis] for x in cluster]
            written=[v for v,w in values if w]
            size.append(f'{written[0]:g}' if written else f'약 {np.median([v for v,_ in values]):.1f}')
        variants=defaultdict(list)
        for i in items:
            variants[re.sub(r'\s+',' ',i['note'].replace(' ? ',' · ').strip().upper()) or '가공 미확인'].append(i)
        subgroups=[dict(note=note,total=sum(i['qty'] for i in members),items=members)
                   for note,members in sorted(variants.items())]
        groups.append(dict(size=' × '.join(size),drawings=drawings,total=sum(i['qty'] for i in items),
                           estimated=any(i['estimated'] for i in items),variants=subgroups))
    groups.sort(key=lambda g:(-g['total'],g['size']))
    for number,g in enumerate(groups,1):
        g['id']=f'P{number:03d}'
    return dict(groups=groups,excluded=excluded)


def save_groups(root,data,profiles):
    summary=make_groups(data,profiles)
    (root/'part_groups.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    data['groups']=summary['groups']
    data['totals'],data['sources'],data['separate']=[],[],[]
    for g in summary['groups']:
        quality='환산 포함' if g['estimated'] else '기재 치수'
        data['totals'].append([g['id'],g['size'],quality,g['drawings'],g['total'],len(g['variants'])])
        for index,variant in enumerate(g['variants'],1):
            ref=f"{g['id']}-{index}"
            for i in variant['items']:
                data['sources'].append([g['id'],ref,variant['note'],i['code'],i['name'],i['label'],
                                        i['size'],i['qty'],i['rotation'],i['path']])
    data['separate']=[[i['code'],i['label'],i.get('size',''),i['qty'],i['reason'],i['path']]
                      for i in summary['excluded']]
    data['variants']=[[g['id'],f"{g['id']}-{n}",g['size'],v['note'],v['total'],
                       ' + '.join(f"{i['code']} {i['label']} ({i['qty']})" for i in v['items'])]
                      for g in summary['groups'] for n,v in enumerate(g['variants'],1)]
