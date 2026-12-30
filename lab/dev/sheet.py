"""Many pictures on one sheet: python lab/dev/sheet.py "folder/*.jpg" out.jpg <first> <count> [width] [columns]"""
import sys,glob,cv2,numpy as np
fs=sorted(glob.glob(sys.argv[1])); a,b=int(sys.argv[3]),int(sys.argv[4]); w=int(sys.argv[5]) if len(sys.argv)>5 else 330; c=int(sys.argv[6]) if len(sys.argv)>6 else 5
t=[cv2.imread(f) for f in fs[a:a+b]]; t=[cv2.resize(i,(w,w*i.shape[0]//i.shape[1]),interpolation=cv2.INTER_AREA) for i in t]
while len(t)%c: t.append(np.full_like(t[0],255))
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(t[i:i+c]) for i in range(0,len(t),c)]))
