from ex import *
from vector_pdf import save_view
from bom_progress import stage_items
from roi_guard import guarded_roi, compare_candidates
from edge_detector import detect_edges
import re, math, json, string, shutil, collections
from pathlib import Path
ROOT=Path(os.environ.get('BOM_OUTPUT', '/mnt/data/BOM_review_v3')); ROOT.mkdir(parents=True,exist_ok=True)
ROI_AUDIT=[]
regions.update({16:(.14,.235,.78,.47),7:(.17,.355,.80,.55),8:(.13,.645,.90,.88),12:(.17,.355,.81,.55),13:(.17,.355,.81,.55),9:(.145,.365,.41,.70),10:(.225,.145,.70,.74),11:(.22,.20,.61,.69)})
COLORS=['#B91C1C','#1D4ED8','#15803D','#9333EA','#C2410C','#0E7490','#A21CAF','#854D0E','#047857','#BE185D','#4338CA','#475569','#0369A1','#A16207','#6D28D9','#B45309','#065F46','#7C3AED','#9F1239','#334155','#2563EB','#C026D3','#0F766E','#DC2626','#7E22CE','#166534']
FONT=os.environ.get('BOM_FONT','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
rows=[]; placements=[]; docs=[]; detail_rows=[]; groups={}; meta={}; allg={}
for ix,page in enumerate(p,1):
 t=page.get_text();code=re.search(r'BP\d{3}-\d{6}-\d{2}',t).group(); name=re.findall(r'([^\n]+)\nDWG\.\s*\nNAME',t)[0];meta[ix]=(code,name,t);groups.setdefault(code,[]).append(ix)
def pdfrect(page,reg):return fitz.Rect(reg[0]*page.rect.width,reg[1]*page.rect.height,reg[2]*page.rect.width,reg[3]*page.rect.height)
def ptbox(b,r,s):
 x,y,w,h=b[:4];return fitz.Rect(r.x0+x/s,r.y0+y/s,r.x0+(x+w)/s,r.y0+(y+h)/s)
def xybox(ix,b):return pdfrect(p[ix-1],(b[0]/1447,b[1]/1024,b[2]/1447,b[3]/1024))
def expanded(r,m,page):return (r+(-m,-m,m,m)) & page.rect
def add(code,key,name,dim,items,ref,note,status='확인 필요',qty=None):
 if items:allg.setdefault(code,[]).append(dict(key=key,name=name,dim=dim,items=items,ref=ref,note=note,status=status,qty=len(items) if qty is None else qty))
def man(ix,key,name,dim,boxes,ref,note,status='확인 필요',qty=None):add(meta[ix][0],key,name,dim,[(ix,xybox(ix,b)) for b in boxes],ref,note,status,qty)
def get_components(a):
 b=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));n,l,stats,c=cv2.connectedComponentsWithStats(b,8); boxes=[]
 for x,y,w,h,ar in stats[1:]:
  if min(w,h)<5 or max(w,h)<14 or ar<25 or w>a.shape[1]*.85 or h>a.shape[0]*.9:continue
  boxes.append((int(x),int(y),int(w),int(h),int(ar)))
 return [q for q in boxes if not any(z[0]<=q[0]+1 and z[1]<=q[1]+1 and z[0]+z[2]>=q[0]+q[2]-1 and z[1]+z[3]>=q[1]+q[3]-1 and z[2]*z[3]>q[2]*q[3]*1.12 for z in boxes)],stats

def iou(a,b):
 x,y,w,h=a[:4];X,Y,W,H=b[:4];z=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y));return z/max(1,w*h+W*H-z)
def match_inside(a,b,w,h):
 x,y,bw,bh=b[:4];x0=max(0,x-3);y0=max(0,y-3);img=cv2.dilate(a[y0:min(a.shape[0],y+bh+3),x0:min(a.shape[1],x+bw+3)],np.ones((3,3),np.uint8));out=[]
 if w>img.shape[1] or h>img.shape[0] or min(w,h)<4:return out
 template=np.zeros((h,w),np.uint8);cv2.rectangle(template,(0,0),(w-1,h-1),255,1)
 res=cv2.matchTemplate(img,template,cv2.TM_CCORR_NORMED,mask=template);res[~np.isfinite(res)]=0
 for j in range(5):
  _,v,_,(xx,yy)=cv2.minMaxLoc(res)
  if v<.94:break
  b1=(x0+xx,y0+yy,w,h)
  if all(iou(b1,B)<.3 for B in out):out.append(b1)
  res[max(0,yy-5):yy+6,max(0,xx-5):xx+6]=0
 return out
short={2,5,16,17,20};long={1,3,4,6,14,15,18,19,21,22}
shapes=[('small',26,40,'소형 세로 블록','26 × 40','탭 관통/깊이·높이 차이 확인. 동일 평면 외형 기준 임시 그룹.'),('horiz',35,10,'소형 가로 블록','35 × 10','2탭 외형. 높이 및 탭 규격 확인.'),('mid',225,60,'가로 장착 블록','225 × 60','3탭 형태. 관통/깊이와 높이 확인.'),('long',290,60,'장축 장착 블록','290 × 60','3탭 형태. 탭 배치 방향과 높이 확인.'),('tall',30,60,'세로 장착 블록','60 (길이); 폭 미확정','20 탭 간격은 폭이 아님. 폭 및 높이 확인.'),('square',20,20,'소형 정사각 블록','20 × 20','단일 탭 외형. 용접 여부 확인.')]
def collect_auto(ix,a,r,s):
 page=p[ix-1];code,name,t=meta[ix];sc=(72/25.4)*(2/15 if ix in short else .1)*s
 raw,stats=get_components(a);m=max(stats[1:],key=lambda z:z[2]*z[3]);mx,my,mw,mh=map(int,m[:4]);
 if mw<a.shape[1]*.65:
  yy,xx=np.where(a>0);mx,my,mw,mh=int(xx.min()),int(yy.min()),int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1)
 mainbox=ptbox((mx,my,mw,mh),r,s);ref=f'PDF p.{ix} 평면도·상세도·단면도'
 dim='3300 (전체 길이); 593 (폭 방향 치수); 두께 미확정' if '\n3300\n' in t else ('2740 (전체 길이); 두께·전체 폭 미확정' if ix in short else '593 (폭 방향 치수); 전체 길이·두께 미확정')
 add(code,'body','본체 판재',dim,[(ix,mainbox)],ref,'본체 단위 1개. 원판 분할/접합 및 두께 적용부 확인 필요.','본체 확인')
 add(code,'rim','외곽 테두리 후보','미확정',[(ix,mainbox)],ref,'외곽 이중 윤곽 검토 위치. 본체와 일체 가능; 분할 및 실제 부품 수량 미확정.','수량 미확정','미확정')
 if ix in short:
  ew=max(4,mainbox.width*.012);edges=[(ix,fitz.Rect(mainbox.x0-2,mainbox.y0+mainbox.height*.14,mainbox.x0+ew,mainbox.y1-mainbox.height*.10)),(ix,fitz.Rect(mainbox.x1-ew,mainbox.y0+mainbox.height*.14,mainbox.x1+2,mainbox.y1-mainbox.height*.10))]
  add(code,'edge','양 끝 측면 가공·접합부 후보','PT 1/2" TAP; 외형 미확정',edges,f'PDF p.{ix} DETAIL A/B 및 SECTION B-B','양쪽 측면 2개 검토 위치. 일체 가공 또는 별도 부품 여부 미확정.','수량 미확정','미확정')
 found=[];extra=[]
 for b in raw:
  x,y,w,h,ar=b;W=w/sc;H=h/sc
  if not(mx-10<=x+w/2<=mx+mw+10 and my-10<=y+h/2<=my+mh+10):continue
  if ix in long and 430<H<550 and 95<W<280:
   k='flange148' if W<175 else 'flange262';ww=round((148 if k=='flange148' else 262)*sc)+1;hh=round(520*sc)+1;b=(round(x+(w-ww)/2),round(y+(h-hh)/2),ww,hh,ar);found.append((k,b));continue
  match=[k for k,ww,hh,*_ in shapes if abs(W-ww)<=3 and abs(H-hh)<=3]
  if match:found.append((match[0],b));continue
  if W<360 and H<130 and (W>42 or H>60):
   matched=[]
   for k0,ww,hh,*_ in sorted(shapes,key=lambda q:q[1]*q[2],reverse=True):
    if W<ww-3 or H<hh-3:continue
    for v in match_inside(a,b,round(ww*sc)+1,round(hh*sc)+1):
     if all(iou(v,v0)<.35 for _,v0 in matched):matched.append((k0,v))
   if matched:found.extend(matched);continue
  if W<350 and H<180 and min(W,H)>6:extra.append(b)
 clean=[]
 for k,b in found:
  if not any(iou(b,B)>.45 for K,B in clean):clean.append((k,b))
 by=collections.defaultdict(list)
 for k,b in clean:by[k].append((ix,ptbox(b,r,s)))
 for k,ww,hh,nm,dim,nt in [('flange148',148,520,'끝단 협폭 플랜지','148 × 520','상세/단면 용접·자리파기 참조. 링 일체 가공 여부 확인.'),('flange262',262,520,'끝단 광폭 플랜지','262 × 520','상세/단면 용접·자리파기 참조. 링 일체 가공 여부 확인.')]+shapes:
  if not by[k]:continue
  nums=[str(ww),str(hh)] if k!='tall' else ['60']
  if any(not re.search(r'(?<!\d)'+z+r'(?!\d)',t) for z in nums):dim='미확정 (평면 외형 기준)'
  rr=ref
  if ix in [1,4]:rr=f'PDF p.{ix} '+('DETAIL F/G, A/B; SECTION B-B' if k.startswith('flange') else 'DETAIL H/J; 평면도')
  elif ix in [2,5]:rr=f'PDF p.{ix} DETAIL C; 평면도'
  elif ix in [3,6]:rr=f'PDF p.{ix} '+('DETAIL D/E, A/B; SECTION B-B' if k.startswith('flange') else 'DETAIL C; 평면도')
  add(code,k,nm,dim,by[k],rr,nt)
 for j,b in enumerate(extra,1):
  if any(iou(b,B)>.35 for _,B in clean):continue
  add(code,f'other{j}','기타 형상 후보','미확정',[(ix,ptbox(b,r,s))],ref,'별도 형상. 복합 접합부/독립부품/가공부 여부 확인 필요.')
 print(ix,code,[(k,len(v)) for k,v in by.items() if v],len(extra),flush=True)
for ix in stage_items(sorted(short|long),5,23,'본체 및 내부 형상 검출',label=lambda i:meta[i][0]):
 page=p[ix-1];code=meta[ix][0];initial=regions[ix]
 a,r,s,proposed,audit=guarded_roi(page,initial,mask)
 if proposed!=initial:
  old_a,old_r,old_s=mask(page,initial)
  collect_auto(ix,old_a,old_r,old_s);before=allg.pop(code)
  collect_auto(ix,a,r,s);after=allg[code]
  comparison=compare_candidates(before,after,old_a,old_r,a,r,s)
  audit['comparison']=comparison
  if comparison['accepted']:
   regions[ix]=proposed
  else:
   allg[code]=before; audit['proposed']=list(proposed);audit['final']=list(initial);audit['status']='review_candidate_change_rollback'
 else:
  collect_auto(ix,a,r,s)
 ROI_AUDIT.append(dict(page=ix,code=code,**audit))
# Independently inspected CB drawings (positions correspond to each page preview coordinate system).
# p8 is the complete main view of the p7/p8 drawing, not counted twice.
man(8,'body','본체 판재','미확정',[(202,674,1288,889)],'p.7 평면도, p.8 평면도/SECTION P-P','판재 연결부 및 원판 분할 확인.','본체 확인')
man(8,'rim','외곽 절곡·테두리 후보','미확정',[(202,674,1288,889)],'p.7 DETAIL A/SECTION B-B, E-E; p.8 평면도','절곡·용접부. 본체와 중복 가능.','수량 미확정','미확정')
man(8,'long','장축 장착판/하우징','785 (구간); 전체 미확정',[(265,702,656,763),(807,702,1198,763)],'p.7 DETAIL H, SECTION F-F; p.8 DETAIL P1/P2','2개 하우징 외형. 내부 판재 분할 미확정.')
man(8,'ring','원형 플랜지(링)','Ø240 / Ø200 표기',[(293,777,379,862),(564,777,650,862),(835,777,921,862),(1105,777,1191,862)],'p.7 [4부분] 상세, p.8 평면도','원형 개구 자체가 아닌 주변 링 후보; 용접 구조 확인.')
man(8,'smallv','소형 세로 브라켓','미확정',[(400,804,414,823),(671,804,685,823),(942,804,956,823),(1212,804,1226,823)],'p.7 [4부분] 상세; p.8 평면도','독립 블록 여부 및 규격 확인.')
man(8,'smallh','하단 가로 브라켓','미확정',[(271,851,298,868),(390,851,416,868),(542,851,569,868),(661,851,687,868),(813,851,839,868),(931,851,958,868),(1083,851,1110,868),(1202,851,1228,868)],'p.7 [4부분] 상세; p.8 평면도','용접 브라켓인지 일체 가공부인지 확인.')
man(8,'upper','상부 하우징 장착블록','미확정',[(342,705,373,724),(614,705,646,724),(884,705,917,724),(1157,705,1188,724)],'p.7 DETAIL H/H1; p.8 평면도','하우징에 각 2개, 독립 여부 확인.')
man(8,'pipe','원형 파이프/관통부 후보','C-PVC 25A(SEKISUI); 대응 미확정',[(224,763,246,786),(693,720,716,743),(716,741,739,764),(1220,763,1242,785),(1251,763,1273,785),(713,826,727,840)],'p.7 DETAIL A2/A3/A4, SECTION A-A/B-B/E-E; p.8 평면도','구멍/파이프 대응 확인. 가공홀이면 제외.','수량 미확정','미확정')
man(8,'endtabs','하우징 측면 돌출부 후보','미확정',[(256,737,266,750),(655,737,665,750),(797,737,808,750),(1197,737,1207,1207 if False else 750)],'p.7 DETAIL H, p.8 평면도','장축 하우징 양측 돌출부. 일체 여부 확인.')
# p9/p10/p11 count from p10; other projections provide corroboration.
man(10,'body','본체 판재','773 × 688 (외형 치수)',[(337,148,1006,747)],'p.9 평면도, p.10 평면도, p.11 SECTION E-E','본체 1개.','본체 확인')
man(10,'rim','외곽 테두리 후보','미확정',[(337,148,1006,747)],'p.9 DETAIL W/SECTION A-A/B-B; p.11 SECTION E-E','외곽 이중선 및 해칭부. 분할 여부 확인.','수량 미확정','미확정')
man(10,'ring','대형 원형 링/삽입부 후보','Ø591/567/562/554/550 (p.9 단면); Ø610/645 (p.11)',[(407,227,936,742)],'p.9 SECTION A-A/DETAIL W; p.10 평면도; p.11 SECTION E-E','각 직경은 서로 다른 층/단면 치수로, 한 부품 규격으로 단정하지 않음.')
for key,nm,dim,box,ref,note in [
 ('leftv','세로 장착판','35 × 120',(357,229,393,337),'p.9 DETAIL A','6-M4 TAP DP10'),('leftsmall','사각 장착블록(원형 홀)','40 × 45; Ø32 THRU',(393,249,437,297),'p.9 DETAIL A','4-M4 TAP DP10'),('leftlarge','사각 장착블록(원형 홀)','55 × 60; Ø35 THRU',(450,199,503,258),'p.9 DETAIL A','4-M5 TAP DP10'),('top','가로 장착판','140 × 40',(525,185,647,223),'p.9 DETAIL B','양쪽 2개소 동일 표기. 평면 1곳 표시; 반대면 여부 확인.'),('squarehole','사각 개구 장착블록','60 × 60; 34 × 34 개구',(811,206,869,265),'p.9 DETAIL D','4-M5 TAP DP10'),('rightlarge','대형 원형 홀 장착블록','65 × 70; Ø43 THRU',(893,189,953,255),'p.9 DETAIL D','4-M5 TAP DP10'),('rightbar','우측 가로 장착판','95 × 35',(888,268,973,300),'p.9 DETAIL D','4-M4 TAP DP10'),('rightsmall','소형 원형 홀 용접블록','45 × 45; Ø28; 10T',(929,329,973,376),'p.10 DETAIL F','10T 별도 가공 후 용접 명시')]:
 man(10,key,nm,dim,[box],ref+'; p.10 평면도',note,'용접 지시 확인' if key=='rightsmall' else '확인 필요')
# p12 PVC
man(12,'body','본체 판재','1557 / 1580 (판재 연결 부분); 615 (폭 방향 치수)',[(254,373,1158,552)],'p.12 평면도','원판 분할 수량 별도 확인.','본체 확인')
man(12,'rim','외곽 절곡·테두리 후보','미확정',[(254,373,1158,552)],'p.12 DETAIL G1 [4부분], SECTION A-A/B-B/C-C/D-D','본체와 중복 가능.','수량 미확정','미확정')
man(12,'ring','원형 장착 플랜지','P.C.D.220; 외경·내경 미확정',[(329,458,401,529),(554,458,626,529),(779,458,851,529),(1005,458,1077,529)],'p.12 하단 [4부분] 상세; SECTION B-B','4개 링 외곽. 독립부품 여부 확인.')
man(12,'z','세로 장착 블록 Z','26 (폭); 길이 미확정',[(331,405,342,445),(487,405,497,445),(617,405,627,445),(791,405,802,445),(917,405,927,445),(1070,405,1080,445)],'p.12 DETAIL Z [6개소 동일]','6개 위치, 4-M5 TAP DP10.')
man(12,'w','세로 장착 블록 W','40 (폭); 길이 미확정',[(466,415,481,447),(705,415,719,447),(928,415,943,447)],'p.12 DETAIL W [3개소 동일]','3개 위치, 4-M5 TAP DP10.')
man(12,'small','소형 세로 장착블록','미확정',[(418,481,430,499),(644,481,656,499),(870,481,882,499),(1095,481,1107,499)],'p.12 [4부분] 하단 상세','독립부품 여부 확인.')
man(12,'flangeH','소형 원형 용접 플랜지 H','미확정',[(266,441,295,469)],'p.12 세부 H, SECTION A-A','별도 가공/용접 및 정확한 규격 확인.')
man(12,'flangeI','소형 원형 용접 플랜지 I','미확정',[(1119,408,1146,436)],'p.12 세부 I, SECTION D-D','H와 탭/규격 차이 확인.')
man(12,'pipes','원형 돌출·개구부 후보','C-PVC 50A(SEKISUI), 1" C-PVC PIPE; 대응 미확정',[(1103,404,1124,424),(1103,427,1124,447),(1127,446,1148,467),(678,482,692,496)],'p.12 SECTION A-A/C-C/D-D','가공홀이면 제외.','수량 미확정','미확정')
# p13 PP, independently mapped.
man(13,'body','본체 판재','1557 / 1580 (판재 연결 부분); 615 (폭 방향 치수)',[(254,373,1158,552)],'p.13 평면도','원판 분할 수량 별도 확인.','본체 확인')
man(13,'rim','외곽 절곡·테두리 후보','미확정',[(254,373,1158,552)],'p.13 DETAIL G1 [4부분] 및 SECTION A-A/B-B/C-C/D-D','본체와 중복 가능.','수량 미확정','미확정')
man(13,'ring','원형 장착 플랜지','P.C.D.220; 외경·내경 미확정',[(329,458,401,529),(554,458,626,529),(779,458,851,529),(1005,458,1077,529)],'p.13 [4부분] 하단 상세; SECTION B-B','4개 링 외곽. 독립 여부 확인.')
man(13,'z','세로 장착 블록 Z','26 (폭); 길이 미확정',[(331,428,342,445),(487,428,497,445),(616,428,627,445),(791,428,802,445),(917,428,927,445),(1070,428,1080,445)],'p.13 DETAIL Z [6개소 동일]','6개 위치; PP 10T 별도 가공 용접 문구 대응 확인.')
man(13,'w','세로 장착 블록 W','40 (폭); 길이 미확정',[(466,415,481,447),(705,415,719,447),(928,415,943,447)],'p.13 DETAIL W [3개소 동일]','3개 위치, 4-M5 TAP DP10.')
man(13,'small','소형 세로 장착블록','미확정',[(418,481,430,499),(644,481,656,499),(870,481,882,499),(1095,481,1107,499)],'p.13 [4부분] 하단 상세','독립부품 여부 확인.')
man(13,'flangeH','소형 원형 용접 플랜지 H','미확정',[(266,441,295,469)],'p.13 세부 H 및 SECTION A-A','별도 가공 후 용접 명기.')
man(13,'flangeI','소형 원형 용접 플랜지 I','미확정',[(1119,408,1146,436)],'p.13 세부 I 및 SECTION D-D','별도 가공 후 용접 명기.')
man(13,'pipe','원형 돌출·개구부 후보','PP PIPE 50A(SAMSUNG); 1" NPT TAP',[(1103,427,1124,447),(1127,446,1148,467),(677,480,694,498)],'p.13 SECTION A-A/C-C/D-D','가공홀/파이프 대응 확인.','수량 미확정','미확정')
# Postprocess only after original detection and ROI regression.
EDGE_AUDIT=[]; FRAME_AUDIT=[]
for code,gs in allg.items():
 for i,g in enumerate(gs):g['label_index']=i
 body=next((g for g in gs if g['key']=='body'),None)
 if body:
  for g in list(gs):
   if g['key']=='rim' and g['items']==body['items']:
    body['note']+=' | 중복 테두리 후보를 본체 비고로 통합: '+g['note']+' 참조: '+g['ref']
    gs.remove(g);FRAME_AUDIT.append({'code':code,'removed':'rim','reason':'same page and exact bounding box as body','former_label_index':g['label_index']})
for ix in stage_items(sorted(short|long),23,32,'측면 형상 검출',label=lambda i:meta[i][0]):
 page=p[ix-1];code=meta[ix][0];gs=allg[code];a,r,s=mask(page,regions[ix]);sc=(72/25.4)*(2/15 if ix in short else .1)*s
 candidates,ev=detect_edges(a,sc);accepted=[]
 existing=[(g,box) for g in gs if g['key'] not in ('body','rim','edge') for i,box in g['items'] if i==ix]
 for c in candidates:
  box=ptbox(c['box_px'],r,s)
  if any((box&b).get_area()/max(1e-9,min(box.get_area(),b.get_area()))>.6 for g,b in existing):
   c['decision']='duplicate_existing';continue
  c['decision']='review_candidate';c['box_pt']=list(box);accepted.append((c,box))
 if accepted:
  clusters=[]
  for c,b in accepted:
   sizes=c['box_px'][2:4];match=next((cl for cl in clusters if max(abs(x-y) for x,y in zip(sizes,cl[0][0]['box_px'][2:4]))<=2),None)
   if match is None:clusters.append([(c,b)])
   else:match.append((c,b))
  next_label=max(g['label_index'] for g in gs)+1
  for j,cl in enumerate(clusters,1):
   dim='미확정';ref=f'PDF p.{ix} 평면도; 측면/단면 대조 필요'
   note='본체 연결 형상 중 외벽 돌출부. 독립부품/일체 가공 여부 확인 필요. 숫자 수량은 후보 위치 수.'
   if ix in short and len(cl)==2 and {c['side'] for c,b in cl}=={'left','right'}:
    ref=f'PDF p.{ix} DETAIL A/B, SECTION B-B 및 평면도'
    note+=' PT 1/2" TAP 측면 형상과 대응 가능; 정확한 규격 및 별도 품목 여부 확인.'
    if ix==2:dim='Ø33.5; 돌출 10 (DETAIL A/B 대응 검토); 전체 길이 미확정'
   add(code,f'edge_protrusion{j}','측면 돌출 연결부 후보',dim,[(ix,b) for c,b in cl],ref,note,'확인 필요')
   gs[-1]['label_index']=next_label+j-1
  if {c['side'] for c,b in accepted} >= {'left','right'}:
   for g in list(gs):
    if g['key']=='edge':
     body=next(x for x in gs if x['key']=='body');body['note']+=' | 기존 측면 광역 검토 위치: '+g['note']+' '+g['ref'];gs.remove(g)
     ev['broad_edge_review_moved_to_body']=True
 EDGE_AUDIT.append({'code':code,'page':ix,**ev,'candidates':candidates,'added_positions':len(accepted)})
 if os.environ.get('BOM_DETECT_ONLY')!='1' and (not os.environ.get('BOM_PREVIEW_CODE') or code==os.environ['BOM_PREVIEW_CODE']):
  folder=ROOT/code;folder.mkdir(exist_ok=True);Image.fromarray(255-a).save(folder/'geometry_mask.png')
for code in groups:
 if code not in {e['code'] for e in EDGE_AUDIT}:EDGE_AUDIT.append({'code':code,'status':'manual_view_not_automatically_scanned','added_positions':0})
json.dump(EDGE_AUDIT,open(ROOT/'edge_audit.json','w'),ensure_ascii=False,indent=2)
json.dump(FRAME_AUDIT,open(ROOT/'frame_audit.json','w'),ensure_ascii=False,indent=2)

# Record audit and enable fast detection-only regression before rendering.
json.dump(ROI_AUDIT,open(ROOT/'roi_audit.json','w'),ensure_ascii=False,indent=2)
serial={code:[dict(g,items=[[ix,*list(rect)] for ix,rect in g['items']]) for g in gs] for code,gs in allg.items()}
json.dump(serial,open(ROOT/'candidate_snapshot.json','w'),ensure_ascii=False,indent=2)
if os.environ.get('BOM_DETECT_ONLY')=='1':
 raise SystemExit(0)
# Every original page and four overlapping enlarged source regions; detailed index from actual text.
for code,pages in stage_items(groups.items(),32,48,'도면 이미지 생성',label=lambda pair:pair[0]):
 if os.environ.get('BOM_PREVIEW_CODE') and code!=os.environ['BOM_PREVIEW_CODE']:continue
 folder=ROOT/code;folder.mkdir(exist_ok=True)
 for ix in pages:
  page=p[ix-1];suff='' if ix==pages[0] else f'_p{ix:02d}'
  save_view(page,folder/f'full_page{suff}.pdf');save_view(page,folder/f'main_view{suff}.pdf',pdfrect(page,regions[ix]))
  qdir=folder/f'details_p{ix:02d}';qdir.mkdir(exist_ok=True)
  for j,qr in enumerate([(0,0,.56,.56),(.44,0,1,.56),(0,.44,.56,1),(.44,.44,1,1)],1):save_view(page,qdir/f'quadrant_{j}.pdf',pdfrect(page,qr))
  lines=[]
  for block in page.get_text('dict')['blocks']:
   for line in block.get('lines',[]):
    txt=''.join(span['text'] for span in line['spans']).strip()
    if txt:lines.append((txt,fitz.Rect(line['bbox'])))
  for j,(txt,b) in enumerate(lines):
   islabel=re.match(r'^(DETAIL|SECTION|세부 정보|세부\s+[A-Z])\b',txt,re.I) and 'SEE DETAIL' not in txt.upper()
   isweld=('용접' in txt or 'WELDING' in txt.upper() or '별도 가공' in txt or '개별 가공' in txt) and '접합부는' not in txt
   if not(islabel or isweld):continue
   cx=(b.x0+b.x1)/2;cy=(b.y0+b.y1)/2;qd=1+(cx>page.rect.width*.5)+2*(cy>page.rect.height*.5)
   near=[z for z,bb in lines if abs((bb.x0+bb.x1)/2-cx)<page.rect.width*.04 and abs((bb.y0+bb.y1)/2-cy)<page.rect.height*.025 and z!=txt]
   detail_rows.append([code,ix,txt+(' / '+' | '.join(near[:3]) if islabel else ''),f'{code}/{qdir.name}/quadrant_{qd}.pdf','라벨/용접 문구 자동 색인; 인접 치수 및 부품 대응은 검토 필요'])
 print('rendered',code,pages,flush=True)
# Original crop per candidate and counted-location map.
for code,pages in stage_items(groups.items(),48,66,'부품 이미지 및 위치도 생성',label=lambda pair:pair[0]):
 if os.environ.get('BOM_PREVIEW_CODE') and code!=os.environ['BOM_PREVIEW_CODE']:continue
 folder=ROOT/code;gs=allg[code];labels={};perpage=collections.defaultdict(list)
 for index,g in enumerate(gs):
  index=g.get('label_index',index);label=string.ascii_uppercase[index] if index<26 else 'A'+string.ascii_uppercase[index-26];color=COLORS[index%len(COLORS)];labels[label]=(g,color)
  for k,(ix,r) in enumerate(g['items'],1):
   perpage[ix].append((label,k,g,color,r));placements.append([code,label,f'{label}{k:02d}',ix,round(r.x0,2),round(r.y0,2),round(r.x1,2),round(r.y1,2),'검토 위치(수량 미확정)' if isinstance(g['qty'],str) else '후보 1개',color])
  ix,rect=g['items'][0];page=p[ix-1];rep=expanded(rect,max(3,min(18,rect.width*.16+rect.height*.05)),page);save_view(page,folder/f'{label}.pdf',rep)
  rows.append([code,meta[pages[0]][1],label,g['name'],g['dim'],g['qty'],g['ref'],f'{code}/{label}.pdf',g['note'],g['status'],len(g['items']),color])
 primary=max(perpage,key=lambda ix:len(perpage[ix]))
 for ix in pages:
  fn='detect_map.pdf' if ix==primary else f'detect_map_p{ix:02d}.pdf'
  page=p[ix-1];reg=pdfrect(page,regions[ix]);items=perpage.get(ix,[])
  for _,_,_,_,r in items:reg|=expanded(r,6,page)
  entries=[(label+('?' if isinstance(g['qty'],str) else f'{k:02d}'),r,col,g['key'] in ('body','rim')) for label,k,g,col,r in items]
  legend=[(label,g['qty'] if isinstance(g['qty'],int) else '?',col) for label,(g,col) in labels.items()] if items else []
  save_view(page,folder/fn,reg,entries=entries,legend=legend,title=f"{code}  |  PDF p.{ix}  |  "+('CANDIDATE LOCATIONS' if items else 'REFERENCE VIEW - DO NOT RECOUNT'))
 if primary!=pages[0]:
  if not (os.environ.get('BOM_RESUME_RENDER')=='1' and (folder/f'main_view_p{pages[0]:02d}.pdf').is_file()):shutil.copyfile(folder/'main_view.pdf',folder/f'main_view_p{pages[0]:02d}.pdf')
  shutil.copyfile(folder/f'main_view_p{primary:02d}.pdf',folder/'main_view.pdf')
 docs.append([code,meta[pages[0]][1],', '.join(map(str,pages)),len(gs),sum(g['qty'] for g in gs if isinstance(g['qty'],int)),sum(isinstance(g['qty'],str) for g in gs),primary,f'{code}/detect_map.pdf','후보 위치 기준. 독립부품·분할 여부 미확정.'])
json.dump({'rows':rows,'placements':placements,'docs':docs,'details':detail_rows},open(ROOT/'bom_data.json','w'),ensure_ascii=False)
print('DATA',len(rows),len(placements),len(docs),len(detail_rows),flush=True)
