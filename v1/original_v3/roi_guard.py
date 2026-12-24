"""Conditional ROI extension. Never changes the vector stroke filter."""
import cv2
import numpy as np


def _components(a):
    return cv2.connectedComponentsWithStats(cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8)), 8)


def guarded_roi(page, initial, mask, step=.02, max_steps=2):
    """Returns (mask, rect, scale, normalized ROI, audit).

    Extend only if the dominant geometry reaches a boundary AND an enlarged
    raster shows real continuation. Reject new, large disconnected geometry.
    This is a conservative heuristic; it cannot infer all view boundaries.
    """
    current=tuple(initial)
    a,r,s=mask(page,current)
    audit={'initial':list(initial),'final':list(initial),'steps':[], 'status':'unchanged'}
    for _ in range(max_steps):
        n,labels,stats,_= _components(a)
        if n<=1: break
        idx=1+int(np.argmax(stats[1:,2].astype(np.int64)*stats[1:,3]))
        x,y,w,h,area=map(int,stats[idx]); H,W=a.shape
        if w<.50*W or h<.15*H:
            audit['status']='review_no_dominant_frame'; break
        # Only a near-clipped dominant frame triggers a probe, not stray marks.
        distances=[x,y,W-(x+w),H-(y+h)]
        sides=[j for j,d in enumerate(distances) if d<=2]
        if not sides: break
        proposed=list(current)
        for j in sides:
            proposed[j]=max(0, current[j]-step) if j<2 else min(1,current[j]+step)
        if tuple(proposed)==current:
            audit['status']='review_page_boundary'; break
        b,rr,ss=mask(page,proposed)
        nn,ll,st,_= _components(b)
        # Find the same component using overlapping foreground coordinates,
        # allowing 1px raster quantization at changed origins.
        ox=round((r.x0-rr.x0)*s); oy=round((r.y0-rr.y0)*s)
        yy,xx=np.where(labels==idx); vals=ll[np.clip(yy+oy,0,b.shape[0]-1),np.clip(xx+ox,0,b.shape[1]-1)]
        counts=np.bincount(vals,minlength=nn); counts[0]=0
        if nn<=1 or counts.max()<.55*len(vals):
            audit['status']='review_frame_match_failed'; break
        newidx=int(counts.argmax()); X,Y,WW,HH,AA=map(int,st[newidx]); BH,BW=b.shape
        old_bounds=(ox,oy,ox+W,oy+H); new_bounds=(X,Y,X+WW,Y+HH)
        extensions=[old_bounds[0]-new_bounds[0],old_bounds[1]-new_bounds[1],new_bounds[2]-old_bounds[2],new_bounds[3]-old_bounds[3]]
        real=[j for j in sides if extensions[j]>=1 and AA>area]
        if not real:
            audit['status']='review_no_continuation'; break
        if set(real)!=set(sides):
            # Do not widen an unconfirmed direction in a combined probe.
            audit['status']='review_mixed_boundary_evidence'; break
        # Adjacent views may enter the newly added margin. Reject if a large
        # independent component lies entirely outside the original raster.
        intruders=[]
        for k,(bx,by,bw,bh,ar) in enumerate(st[1:],1):
            if k==newidx: continue
            overlap=max(0,min(bx+bw,ox+W)-max(bx,ox))*max(0,min(by+bh,oy+H)-max(by,oy))
            if overlap==0 and (bw>=.20*w or bh>=.35*h) and ar>=25:
                intruders.append([int(bx),int(by),int(bw),int(bh)])
        if intruders:
            audit['status']='review_adjacent_geometry';audit['intruders']=intruders;break
        audit['steps'].append({'from':list(current),'to':proposed,'sides':[['left','top','right','bottom'][j] for j in real], 'extension_px':[int(extensions[j]) for j in real]})
        a,r,s,current=b,rr,ss,tuple(proposed)
        audit['final']=list(current);audit['status']='expanded'
    # Explicit warning if expansion limit was reached with frame still clipped.
    if audit['steps'] and audit['status']=='expanded':
        n,lab,st,_=_components(a)
        if n>1:
            X,Y,W,H,A=map(int,st[1+int(np.argmax(st[1:,2].astype(np.int64)*st[1:,3]))])
            if min(X,Y,a.shape[1]-X-W,a.shape[0]-Y-H)<=2:
                audit['status']='expanded_review_still_near_boundary'
    return a,r,s,current,audit


def compare_candidates(before, after, old_a, old_rect, new_a, new_rect, scale, tolerance_pt=0.75):
    """Protect existing non-frame detections. Only accept disappearance of
    unclassified 'other' candidates that touched the old ROI border and now
    belong to the dominant frame. Otherwise roll back for review.
    """
    def flat(gs):
        return [(g['key'], ix, tuple(rect)) for g in gs if g['key'] not in ('body','rim') for ix,rect in g['items']]
    old,new=flat(before),flat(after); used=set(); missing=[]
    for key,ix,box in old:
        matches=[(max(abs(x-y) for x,y in zip(box,b)),j) for j,(k,i,b) in enumerate(new) if j not in used and i==ix and (k==key or (k.startswith('other') and key.startswith('other')))]
        if matches and min(matches)[0]<=tolerance_pt: used.add(min(matches)[1])
        else: missing.append((key,ix,box))
    added=[new[j] for j in range(len(new)) if j not in used]
    n,labels,stats,_=_components(new_a)
    frame=1+int(np.argmax(stats[1:,2].astype(np.int64)*stats[1:,3])) if n>1 else -1
    merged=[]; unverified=[]
    for key,ix,box in missing:
        x0,y0,x1,y1=box
        touches=min(abs(x0-old_rect.x0),abs(y0-old_rect.y0),abs(x1-old_rect.x1),abs(y1-old_rect.y1))<=2/scale
        x0,y0,x1,y1=[round(v*scale) for v in (x0-new_rect.x0,y0-new_rect.y0,x1-new_rect.x0,y1-new_rect.y0)]
        patch=labels[max(0,y0-1):min(labels.shape[0],y1+1),max(0,x0-1):min(labels.shape[1],x1+1)]
        count=np.count_nonzero(patch)
        share=float(np.count_nonzero(patch==frame)/count) if count and frame>0 else 0
        item={'key':key,'page':ix,'box_pt':list(box),'frame_share':round(share,3),'touches_old_border':bool(touches)}
        if key.startswith('other') and touches and share>=.75: merged.append(item)
        else: unverified.append(item)
    return {'accepted':not unverified and not added,'unchanged_positions':len(used),'merged_into_frame':merged,'unverified_missing':unverified,'new_or_shifted_candidates':[{'key':k,'page':i,'box_pt':list(b)} for k,i,b in added]}
