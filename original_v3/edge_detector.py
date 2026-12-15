"""Additional edge pass: find small closed cells of the main connected frame
that protrude beyond a dominant wall. Geometry candidates, not proven parts."""
import cv2
import numpy as np

def detect_edges(a, scale_mm):
    closed=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(closed,8)
    if n<=1: return [], {'status':'no_frame'}
    f=1+int(np.argmax(stats[1:,2].astype(np.int64)*stats[1:,3]))
    x,y,w,h,_=map(int,stats[f]); m=(labels==f).astype(np.uint8)
    if w<.50*a.shape[1] or h<.15*a.shape[0]: return [], {'status':'no_dominant_frame'}
    cols=m.sum(0); rows=m.sum(1); dx=max(1,round(w*.07));dy=max(1,round(h*.15))
    walls={'left':x+int(np.argmax(cols[x:x+dx])), 'right':x+w-dx+int(np.argmax(cols[x+w-dx:x+w])), 'top':y+int(np.argmax(rows[y:y+dy])), 'bottom':y+h-dy+int(np.argmax(rows[y+h-dy:y+h]))}
    contours,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    out=[]; rejected=[]
    for c in contours:
        X,Y,W,H=cv2.boundingRect(c)
        if not(8<=W/scale_mm<=120 and 8<=H/scale_mm<=120):continue
        rectangularity=float(cv2.contourArea(c)/(W*H))
        if rectangularity<.65:continue
        sides=[]
        for side,v in walls.items():
            low,high=(X,X+W-1) if side in ('left','right') else (Y,Y+H-1)
            if low-2<=v<=high+2:
                protrusion=v-low if side in ('left','top') else high-v
                if protrusion>=max(4,round(4*scale_mm)):sides.append((side,protrusion))
        if not sides:
            if min(abs(X-walls['left']),abs(X+W-1-walls['right']),abs(Y-walls['top']),abs(Y+H-1-walls['bottom']))<=2:
                rejected.append({'box_px':[X,Y,W,H],'reason':'no_external_protrusion'})
            continue
        side,dist=max(sides,key=lambda s:s[1]); out.append({'box_px':[X,Y,W,H],'side':side,'protrusion_px':dist,'rectangularity':round(rectangularity,3)})
    out.sort(key=lambda z:(z['side'],z['box_px'][1],z['box_px'][0]))
    return out,{'status':'scanned','walls_px':walls,'rejected':rejected}
