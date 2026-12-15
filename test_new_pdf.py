"""Experimental new-drawing test: no previous page coordinates or part data."""
import argparse,collections,hashlib,json,math,re,string,sys
from pathlib import Path
import fitz,cv2,numpy as np
from PIL import Image
from original_v3.vector_pdf import save_view
from run_local import BASE,choose_pdf,find_font,new_root
from portable_export import export
from original_v3.bom_progress import stage_items,report
from dimensions import title_scale,read_marks
from geometry_core import get_components,iou,match_inside
sys.path.insert(0,str(BASE/'original_v3'))
from roi_guard import guarded_roi,compare_candidates
from edge_detector import detect_edges
COLORS=['#B91C1C','#1D4ED8','#15803D','#9333EA','#C2410C','#0E7490','#A21CAF','#854D0E','#047857','#BE185D','#4338CA','#475569','#0369A1','#A16207','#6D28D9']
TEMPLATES=[(26,40),(35,10),(225,60),(290,60),(30,60),(20,20)]
def write_json(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def render(page,rect=None,zoom=2):
 pix=page.get_pixmap(matrix=fitz.Matrix(zoom,zoom),clip=rect,alpha=False);return Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
def pdfrect(page,roi):return fitz.Rect(roi[0]*page.rect.width,roi[1]*page.rect.height,roi[2]*page.rect.width,roi[3]*page.rect.height)
def ptbox(b,r,s):x,y,w,h=b[:4];return fitz.Rect(r.x0+x/s,r.y0+y/s,r.x0+(x+w)/s,r.y0+(y+h)/s)
def widths(page,paths=None):return collections.Counter(round(float(d['width']),3) for d in (paths if paths is not None else page.get_drawings()) if d.get('width') and d.get('color') is not None)
def mask_for(width,paths=None):
 def mask(page,roi):
  r=pdfrect(page,roi);s=3;a=np.zeros((max(1,round(r.height*s)),max(1,round(r.width*s))),np.uint8)
  for d in (paths if paths is not None else page.get_drawings()):
   if not d.get('width') or d.get('color') is None or abs(d['width']-width)>.035:continue
   if not d['rect'].intersects(r) and not r.contains(d['rect']):continue
   def pt(p):return round((p.x-r.x0)*s),round((p.y-r.y0)*s)
   for v in d['items']:
    if v[0]=='l':cv2.line(a,pt(v[1]),pt(v[2]),255,1)
    elif v[0]=='re':cv2.rectangle(a,pt(v[1].tl),pt(v[1].br),255,1)
    elif v[0]=='qu':cv2.polylines(a,[np.array([pt(v[1].ul),pt(v[1].ur),pt(v[1].lr),pt(v[1].ll)],dtype=np.int32)],True,255,1)
    elif v[0]=='c':
     q=np.array([pt(z) for z in v[1:]]);t=np.linspace(0,1,12)[:,None];poly=((1-t)**3*q[0]+3*(1-t)**2*t*q[1]+3*(1-t)*t**2*q[2]+t**3*q[3]).astype(np.int32);cv2.polylines(a,[poly],False,255,1)
  return a,r,s
 return mask

def view_options(page):
 if page.rotation:raise SystemExit('회전된 PDF 페이지는 현재 미지원.')
 dimension_lines=collections.Counter()
 paths=page.get_drawings()
 read_marks(page,dimension_lines,paths)
 for width,_ in widths(page,paths).most_common(10):
  if width<=0:continue
  a,_,_=mask_for(width,paths)(page,(0,0,1,1))
  H,W=a.shape
  closed=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
  stats=cv2.connectedComponentsWithStats(closed,8)[2]
  for row in stats[1:]:
   x,y,w,h,ink=map(int,row)
   # Exclude sheet frames, title blocks and small annotations.
   if (w>.8*W and h>.8*H) or w>.92*W or h>.92*H or y+h/2>.88*H or min(w,h)<24:continue
   area=w*h/(W*H)
   if area<.003 or ink<w+h:continue
   distance=math.hypot((x+w/2)/W-.5,(y+h/2)/H-.45)
   score=area*min(width,1)/(1+3*distance)
   if dimension_lines[width]>=max(8,.6*sum(dimension_lines.values())):score*=.25
   dx,dy=min(45,.07*w),min(45,.07*h)
   roi=[max(0,(x-dx)/W),max(0,(y-dy)/H),min(1,(x+w+dx)/W),min(1,(y+h+dy)/H)]
   yield score,width,roi

def title_name(page):
 words=page.get_text('words')
 for x,y,right,bottom,label,*_ in words:
  if y<page.rect.height*.7 or label.upper().rstrip(':') not in ('NAME','품명','도명','TITLE'):continue
  # DWG. / NAME often spans two lines beside a single centered value.
  parts=[]
  for u,v,_,b,text,*_ in sorted(words):
   if u<right-1 or u>right+page.rect.width*.25 or abs((v+b-y-bottom)/2)>9:continue
   if text.upper() in ('REV.','DWG.','PAGE','NO.','SCALE'):break
   parts.append(text)
  name=' '.join(parts).strip(' :-')
  if name and not re.search(r'BP\d{3}-\d{6}-\d{2}',name):
   return name
 return '미확정'

def auto_config(doc,digest):
 report(5,'도면번호 읽기',f'총 {len(doc)}쪽')
 groups={}
 for i,page in enumerate(doc,1):
  codes=set(re.findall(r'BP\d{3}-\d{6}-\d{2}',page.get_text()))
  code=next(iter(codes)) if len(codes)==1 else f'PAGE_{i:03d}'
  groups.setdefault(code,[]).append(i)
 items=[]
 for code,pages in stage_items(groups.items(),6,34,'대표 페이지 및 범위 인식',label=lambda pair:pair[0]):
  best=max(((score,i,width,roi) for i in pages for score,width,roi in view_options(doc[i-1])),
           default=None,key=lambda q:q[0])
  if not best:raise SystemExit(f'{code}: 본체 자동 인식 실패. 벡터 PDF인지 확인하고 --manual로 범위를 지정하세요.')
  _,ix,width,roi=best
  scale=title_scale(doc[ix-1])
  print(code,'page',ix,'width',width,'ROI',[round(v,4) for v in roi],'scale',scale)
  if scale is None:print('축척 미확인. mm 환산과 측면 돌출 검출을 생략합니다.')
  items.append(dict(code=code,name=title_name(doc[ix-1]),pages=pages,primary=ix,roi=roi,line_width=width,
                    scale=scale,use_leak_templates=False))
 return {'pdf_sha256':digest,'drawings':items}

def select_config(doc,digest):
 groups={}
 for i,page in enumerate(doc,1):
  codes=sorted(set(re.findall(r'BP\d{3}-\d{6}-\d{2}',page.get_text())))
  if len(codes)==1:code=codes[0]
  else:code=input(f'PDF p.{i} 도면번호 직접 입력 (후보: {codes}): ').strip()
  if not code:raise SystemExit('도면번호가 필요합니다.')
  groups.setdefault(code,[]).append(i)
 items=[]
 for code,pages in groups.items():
  print(f'\n{code}, PDF 페이지: {pages}')
  ix=int(input('수량을 집계할 대표 평면 페이지: ') or pages[0]);assert ix in pages
  page=doc[ix-1];image=render(page,zoom=min(1.2,1400/page.rect.width,850/page.rect.height));a=cv2.cvtColor(np.array(image),cv2.COLOR_RGB2BGR)
  print('전체 제품 평면도를 여백 포함하여 드래그하고 Enter. Esc 취소.')
  x,y,w,h=cv2.selectROI('Select main view - ENTER',a,showCrosshair=True,fromCenter=False);cv2.destroyAllWindows()
  if w<=0 or h<=0:raise SystemExit('ROI 선택 취소')
  print('PDF 선 굵기(pt) 후보:',widths(page).most_common(12))
  width=float(input('제품 형상선 굵기(pt), 위 후보에서 선택: '))
  print('축척은 평면도 기준. 예: 1/10이면 0.1, 2/15이면 0.1333333')
  scale_text=input('평면 축척(예: 1/10): ').strip();terms=scale_text.split('/');scale=float(terms[0])/(float(terms[1]) if len(terms)==2 else 1)
  templates=input('LEAK PLATE 기존 형상 템플릿도 시험? (y/N): ').lower()=='y'
  name=input('품명 (모르면 Enter): ').strip() or '미확정'
  items.append(dict(code=code,name=name,pages=pages,primary=ix,roi=[x/a.shape[1],y/a.shape[0],(x+w)/a.shape[1],(y+h)/a.shape[0]],line_width=width,scale=scale,use_leak_templates=templates))
 return {'pdf_sha256':digest,'drawings':items}
def validate(doc,c,digest):
 if c.get('pdf_sha256')!=digest:raise SystemExit('설정 파일과 PDF 해시 불일치. 신규 PDF마다 설정을 새로 작성하세요.')
 items=c['drawings'];codes=[d['code'] for d in items];pages=[i for d in items for i in d['pages']]
 if len(codes)!=len(set(codes)) or sorted(pages)!=list(range(1,len(doc)+1)):raise SystemExit('도면번호 중복 또는 페이지 누락/중복 설정')
 for d in items:
  if not re.fullmatch(r'[A-Za-z0-9_-]+',d['code']) or d['primary'] not in d['pages']:raise SystemExit('도면번호 또는 대표 페이지 설정 오류')
  x0,y0,x1,y1=d['roi']
  if not(0<=x0<x1<=1 and 0<=y0<y1<=1 and d['line_width']>0 and (d['scale'] is None or d['scale']>0)):raise SystemExit('ROI/선 굵기/축척 설정 오류')
  p=doc[d['primary']-1]
  if p.rotation!=0:raise SystemExit('회전된 PDF 페이지는 현재 미지원. 회전을 콘텐츠에 반영한 PDF가 필요합니다.')
  if not widths(p):raise SystemExit('벡터선 없는 PDF. 스캔본 미지원.')
def candidates(a,r,s,ix,sc,use_templates):
 raw,stats=get_components(a)
 if len(stats)<=1:raise ValueError('형상 마스크가 비어 있습니다. 선 굵기와 ROI 확인 필요.')
 mx,my,mw,mh,_=map(int,max(stats[1:],key=lambda q:int(q[2])*int(q[3])))
 if mw<.50*a.shape[1] or mh<.15*a.shape[0]:raise ValueError('지배적인 본체 형상 미확인. ROI 또는 선 굵기 확인 필요.')
 out=[{'key':'body','items':[(ix,ptbox((mx,my,mw,mh),r,s))]}];found=[]
 for b in raw:
  x,y,w,h,_=b
  if not(mx-10<=x+w/2<=mx+mw+10 and my-10<=y+h/2<=my+mh+10):continue
  if use_templates and sc:
   direct=[(W,H) for W,H in TEMPLATES if abs(w/sc-W)<=3 and abs(h/sc-H)<=3]
   if direct:found.append((b,direct[0]));continue
   hits=[]
   if w/sc<360 and h/sc<130 and (w/sc>42 or h/sc>60):
    for W,H in sorted(TEMPLATES,key=lambda t:t[0]*t[1],reverse=True):
     if w/sc<W-3 or h/sc<H-3:continue
     for v in match_inside(a,b,round(W*sc)+1,round(H*sc)+1):
      if all(iou(v,z)<.35 for z,_ in hits):hits.append((v,(W,H)))
   if hits:found.extend(hits);continue
  found.append((b,None))
 clean=[]
 for b,t in found:
  if all(iou(b,z)<.45 for z,_ in clean):clean.append((b,t))
 for k,(b,t) in enumerate(clean):out.append({'key':f'other{k}' if t is None else f'template_{t[0]}_{t[1]}','items':[(ix,ptbox(b,r,s))],'box':b,'template':t})
 return out

def label(i):
 out='';i+=1
 while i:i,m=divmod(i-1,26);out=string.ascii_uppercase[m]+out
 return out

def split_touching(clusters,a,r,s,sc,ix):
 # Only split into two repeated sizes already seen independently in this view.
 # Require near-complete outlines, disjoint interiors and full bounding coverage.
 if not sc:return []
 sizes=[]
 for j,cl in enumerate(clusters[1:],1):
  w,h=cl[0]['box'][2:4]
  if len(cl)<2 or cl[0]['key']=='edge':continue
  if any(abs(w/sc-W)<=2 and abs(h/sc-H)<=2 for W,H in TEMPLATES):
   sizes.append((j,w,h))
 changes=[]
 for j,cl in enumerate(clusters[1:],1):
  if cl[0]['key']=='edge' or any(k==j for k,_,_ in sizes):continue
  kept=[]
  for item in cl:
   x,y,w,h=item['box'][:4]
   if w/sc>360 or h/sc>150:kept.append(item);continue
   hits=[]
   for k,W,H in sizes:
    if w<W+3 or h<H+3:continue
    for b in match_inside(a,item['box'],W,H):
     u,v,bw,bh=b
     crop=a[max(0,v-1):v+bh+1,max(0,u-1):u+bw+1]
     sides=[crop[:3,:].any(0),crop[-3:,:].any(0),crop[:,:3].any(1),crop[:,-3:].any(1)]
     if min(side.mean() for side in sides)>=.8 and not any(iou(b,z)>.7 for _,z in hits):hits.append((k,b))
   if len(hits)!=2:kept.append(item);continue
   (_,b),(_,z)=hits
   bounds=(min(b[0],z[0]),min(b[1],z[1]),max(b[0]+b[2],z[0]+z[2]),max(b[1]+b[3],z[1]+z[3]))
   gap=max(max(b[t],z[t])-min(b[t]+b[t+2],z[t]+z[t+2]) for t in (0,1))
   if abs(gap)>3 or iou(b,z)>.03 or max(abs(u-v) for u,v in zip(bounds,(x,y,x+w,y+h)))>3:
    kept.append(item);continue
   changes.append(dict(box=list(item['items'][0][1]),labels=[label(k) for k,_ in hits]))
   for k,box in hits:
    clusters[k].append(dict(key='split',items=[(ix,ptbox(box,r,s))],box=box,template=None))
  clusters[j]=kept
 return changes

def analyze(doc,c,root,font):
 data={k:[] for k in ('rows','placements','docs','details')};audits=[];edge_audit=[]
 for d in stage_items(c['drawings'],35,66,'부품 검출 및 이미지 생성',label=lambda d:d['code']):
  code=d['code'];name=d.get('name','미확정');ix=d['primary'];page=doc[ix-1];folder=root/code;folder.mkdir();mask=mask_for(d['line_width']);initial=tuple(d['roi']);a,r,s=mask(page,initial);sc=(d['scale'] or 0)*72/25.4*s
  old=candidates(a,r,s,ix,sc,d.get('use_leak_templates',False));b,rr,ss,proposed,audit=guarded_roi(page,initial,mask);g=old
  if proposed!=initial:
   after=candidates(b,rr,ss,ix,sc,d.get('use_leak_templates',False));comp=compare_candidates(old,after,a,r,b,rr,s);audit['comparison']=comp
   if comp['accepted']:a,r,s,g=b,rr,ss,after
   else:audit['status']='review_candidate_change_rollback';audit['final']=list(initial)
  audits.append(dict(code=code,**audit));Image.fromarray(255-a).save(folder/'geometry_mask.png')
  edges,ev=detect_edges(a,sc) if sc else ([],{'status':'unknown_scale'});accepted=[];existing=[h['items'][0][1] for h in g[1:]]
  for e in edges:
   q=ptbox(e['box_px'],r,s)
   if any((q&z).get_area()/max(1e-9,min(q.get_area(),z.get_area()))>.6 for z in existing):e['decision']='duplicate_existing';continue
   e['decision']='review_candidate';existing.append(q);accepted.append({'key':'edge','box':e['box_px'],'template':None,'items':[(ix,q)]})
  edge_audit.append(dict(code=code,**ev,candidates=edges));clusters=[[g[0]]]
  for h in g[1:]+accepted:
   b=h['box'];kind='edge' if h['key']=='edge' else 'internal';match=next((cl for cl in clusters[1:] if ('edge' if cl[0]['key']=='edge' else 'internal')==kind and cl[0]['template']==h['template'] and max(abs(b[j]-cl[0]['box'][j]) for j in (2,3))<=max(2,round(2*sc))),None)
   if match is None:clusters.append([h])
   else:match.append(h)
  audits[-1]['split_candidates']=split_touching(clusters,a,r,s,sc,ix) if not d.get('use_leak_templates') else []
  for k in d['pages']:
   p=doc[k-1];suff='' if k==ix else f'_p{k:02d}';save_view(p,folder/f'full_page{suff}.pdf');qdir=folder/f'details_p{k:02d}';qdir.mkdir()
   for j,qr in enumerate([(0,0,.56,.56),(.44,0,1,.56),(0,.44,.56,1),(.44,.44,1,1)],1):save_view(p,qdir/f'quadrant_{j}.pdf',pdfrect(p,qr))
   for block in p.get_text('dict')['blocks']:
    for line in block.get('lines',[]):
     t=''.join(z['text'] for z in line['spans']).strip()
     if not (re.match(r'^(DETAIL|SECTION|세부)\b',t,re.I) or '용접' in t or 'WELDING' in t.upper()):continue
     rect=fitz.Rect(line['bbox']);j=1+int((rect.x0+rect.x1)/2>p.rect.width*.5)+2*int((rect.y0+rect.y1)/2>p.rect.height*.5)
     data['details'].append([code,k,t,f'{code}/{qdir.name}/quadrant_{j}.pdf','원문 색인만 제공. 부품 의미 해석 미수행.'])
  save_view(page,folder/'main_view.pdf',r);entries=[];legend=[]
  for j,cl in enumerate(clusters):
   if not cl:continue
   L=label(j);color=COLORS[j%len(COLORS)];first=cl[0];body=j==0;edge=first['key']=='edge';qty=len(cl);nm='본체 후보' if body else '측면 돌출 후보' if edge else '내부 형상 후보';note='별도 가공품/가공홀/홈/일체형 여부 및 실제 규격 확인 필요.'
   if any(h['key']=='split' for h in cl):
    note+=f" 접촉 형상 분리 후보 {sum(h['key']=='split' for h in cl)}개 포함. 일체형 여부 확인 필요."
   if not body:
    w,h=first['box'][2:4]
    if sc:note+=f' 축척 환산 외형 참고: {w/sc:.1f} × {h/sc:.1f} mm (직접 기재 치수 아님).'
    else:note+=' 축척 미확인.'
    if first['template']:note+=f' 기존 형상 템플릿 {first["template"]} 후보. 규격 확정 아님.'
   rect=first['items'][0][1];rep=(rect+(-5,-5,5,5))&page.rect;save_view(page,folder/f'{L}.pdf',rep)
   for k,h in enumerate(cl,1):
    q=h['items'][0][1];txt=f'{L}{k:02d}';entries.append((txt,q,color,body))
    data['placements'].append([code,L,txt,ix,*[round(v,2) for v in q],'후보 위치',color])
   legend.append((L,qty,color))
   data['rows'].append([code,name,L,nm,'미확정',qty,f'PDF p.{ix} 평면도',f'{code}/{L}.pdf',note,'확인 필요',qty,color])
  save_view(page,folder/'detect_map.pdf',r,entries=entries,legend=legend,title=f'{code}  |  PDF p.{ix}  |  CANDIDATE LOCATIONS');data['docs'].append([code,name,', '.join(map(str,d['pages'])),len(legend),sum(len(cl) for cl in clusters),0,ix,f'{code}/detect_map.pdf','신규 도면 실험용. 후보 위치 수만 집계.']);print(code,'candidate types:',len(legend),flush=True)
 write_json(root/'bom_data.json',data);write_json(root/'roi_audit.json',audits);write_json(root/'edge_audit.json',edge_audit);write_json(root/'drawing_config.json',c);return export(root,experimental=True,pdf=doc.name)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('pdf',nargs='?');mode=p.add_mutually_exclusive_group();mode.add_argument('--config',type=Path);mode.add_argument('--manual',action='store_true',help='Select view and settings interactively');p.add_argument('--output-dir',type=Path,default=BASE/'output');p.add_argument('--font');a=p.parse_args();pdf=choose_pdf(a.pdf);digest=hashlib.sha256(pdf.read_bytes()).hexdigest();doc=fitz.open(pdf)
 if a.config:c=json.loads(a.config.read_text(encoding='utf-8'))
 elif a.manual:c=select_config(doc,digest)
 else:c=auto_config(doc,digest)
 report(34,'도면 설정 검증')
 validate(doc,c,digest);root=new_root(a.output_dir);write_json(root/'drawing_config.json',c);print('OUTPUT:',analyze(doc,c,root,find_font(a.font)))
if __name__=='__main__':main()
