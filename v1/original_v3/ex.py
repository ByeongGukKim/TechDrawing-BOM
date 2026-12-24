import fitz,glob,cv2,numpy as np,os
from PIL import Image
p=fitz.open(os.environ.get('BOM_PDF') or glob.glob('/mnt/data/*.pdf')[0]);
# normalized view extents, coordinate from contact images / thumbnails; use actual page 512x512 normalized reference
regions={1:(.075,.15,.67,.39),2:(.065,.15,.74,.43),3:(.065,.415,.67,.635),4:(.07,.15,.665,.39),5:(.065,.15,.74,.43),6:(.065,.415,.67,.635),7:(.075,.39,.82,.68),8:(.12,.67,.88,.9),9:(.12,.36,.48,.75),10:(.10,.16,.71,.71),11:(.14,.12,.61,.72),12:(.13,.35,.91,.64),13:(.115,.37,.82,.65),14:(.065,.42,.67,.66),15:(.065,.18,.67,.46),16:(.065,.19,.74,.45),17:(.065,.15,.74,.43),18:(.065,.25,.67,.54),19:(.065,.40,.67,.65),20:(.065,.15,.74,.43),21:(.065,.40,.67,.65),22:(.065,.15,.67,.39)}
def mask(page,reg):
 r=fitz.Rect(reg[0]*page.rect.width,reg[1]*page.rect.height,reg[2]*page.rect.width,reg[3]*page.rect.height); s=3; a=np.zeros((round(r.height*s),round(r.width*s)),np.uint8)
 for d in page.get_drawings():
  if not d['rect'].intersects(r) and not r.contains(d['rect']): continue
  if abs((d['width'] or 0)-(.51 if page.rect.width<2000 or page.number==12 else (1.44 if page.number==11 else .51)))>.035: continue
  def pt(x):return (round((x.x-r.x0)*s),round((x.y-r.y0)*s))
  for item in d['items']:
   if item[0]=='l':cv2.line(a,pt(item[1]),pt(item[2]),255,1)
   elif item[0]=='re':cv2.rectangle(a,pt(item[1].tl),pt(item[1].br),255,1)
   elif item[0]=='c':
    v=np.array([pt(x) for x in item[1:]]);tt=np.linspace(0,1,12)[:,None]; pts=((1-tt)**3*v[0]+3*(1-tt)**2*tt*v[1]+3*(1-tt)*tt**2*v[2]+tt**3*v[3]).astype(np.int32);cv2.polylines(a,[pts],False,255,1)
 return a,r,s
if __name__=='__main__':
 for i in range(len(p)):
  a,r,s=mask(p[i],regions[i+1]); im=Image.fromarray(255-a);im.thumbnail((1250,500));im.save(f'/mnt/data/mask{i+1}.png')
