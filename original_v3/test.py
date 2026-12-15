from ex import *
from collections import Counter
# derive bounding boxes using contours of closed areas + connected line components
for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22]:
 a,r,s=mask(p[i-1],regions[i]); b=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); n,l,stats,c=cv2.connectedComponentsWithStats(b,8); boxes=[]
 for x,y,w,h,ar in stats[1:]:
  if min(w,h)<5 or max(w,h)<14 or ar<25:continue
  if w> a.shape[1]*.85 or h>a.shape[0]*.9: continue
  boxes.append((x,y,w,h,ar))
 # filter contained boxes
 boxes=[q for q in boxes if not any(z[0]<=q[0]+1 and z[1]<=q[1]+1 and z[0]+z[2]>=q[0]+q[2]-1 and z[1]+z[3]>=q[1]+q[3]-1 and z[2]*z[3]>q[2]*q[3]*1.12 for z in boxes)]
 print(i,len(boxes),Counter((round(w/s,1),round(h/s,1)) for x,y,w,h,ar in boxes).most_common(22))
 im=cv2.cvtColor(255-a,cv2.COLOR_GRAY2BGR)
 for x,y,w,h,ar in boxes:cv2.rectangle(im,(x-2,y-2),(x+w+2,y+h+2),(0,0,255),2)
 cv2.imwrite(f'/mnt/data/test{i}.jpg',im)
