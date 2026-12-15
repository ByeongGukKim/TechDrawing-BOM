from ex import *
from collections import Counter
for i in [1,2,4,5,16,19]:
 a,r,s=mask(p[i-1],regions[i]); b=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); contours,hier=cv2.findContours(b,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE); boxes=[]
 for j,c in enumerate(contours):
  x,y,w,h=cv2.boundingRect(c); ar=cv2.contourArea(c)
  if min(w,h)<5 or max(w,h)<14 or ar<25 or w>a.shape[1]*.8 or h>a.shape[0]*.9 or ar/(w*h)<.72:continue
  # interior contours: background holes, odd depth
  dep=0;k=j
  while hier[0][k][3]!=-1:dep+=1;k=hier[0][k][3]
  if dep%2==0:continue
  boxes.append((x,y,w,h,ar))
 print(i,len(boxes),Counter((round(w/s,1),round(h/s,1)) for x,y,w,h,ar in boxes).most_common(25))
 im=cv2.cvtColor(255-a,cv2.COLOR_GRAY2BGR)
 for x,y,w,h,ar in boxes:cv2.rectangle(im,(x,y),(x+w,y+h),(0,0,255),2)
 cv2.imwrite(f'/mnt/data/holes{i}.jpg',im)
