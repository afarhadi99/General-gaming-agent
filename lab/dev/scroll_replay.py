"""What the scrolling skill sees on pictures saved with --record, when told the keys that were really pressed. Red: solid. No browser.

    python lab/dev/scroll_replay.py runs/<run>/<game>-s10 <game> start count out.png"""
import sys, json, glob
from pathlib import Path
R = Path(__file__).resolve().parent.parent.parent; sys.path[:0] = [str(R / "harness"), str(R / "lab")]
import cv2,numpy as np
from agent import Agent; from protocol import Observation,TOOLS; import games, side_scroll as S
d,gid,st,n,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; g=games.load()[gid]
fs=sorted(glob.glob(f'{d}/*.jpg')); L=[json.loads(l) for l in open(d+'.jsonl')]
a=Agent(); T=[]; first=True
for i in range(st,min(st+n,len(fs))):
    b=open(fs[i],'rb').read(); t=i*.2
    if first:
        a.new_game({**g}); a.mode='play'; a.last_t=t; first=False; a.eye.see(b,t); a.skill.mine=True; a.skill.fresh(); a.eye.gray=None
    a.eye.see(b,t); s=a.skill; s.step()
    st4=[]; 
    for q in L[i]['params'].get('steps',[]): st4+=[( ('ArrowRight' in q['keys'])-('ArrowLeft' in q['keys']), s.jump in q['keys'])]*(q['duration_ms']//50)
    st4=(st4+[(0,False)]*4)[:4]
    if s.pushes: s.pushes[-1]=(round(sum(d for d,_ in st4)/4+1e-9), int(sum(j for _,j in st4)>1))
    s.sent=st4
    im=cv2.imdecode(np.frombuffer(b,np.uint8),1); H,W=im.shape[:2]
    if getattr(s,'mask',None) is not None and s.mode=='play' and s.mask.shape: mk=cv2.resize(s.mask,(W,H),interpolation=cv2.INTER_NEAREST); im[mk>0]=im[mk>0]//2+np.array([0,0,127],np.uint8)
    for x,y,c in s.marks(): cv2.circle(im,(int(x),int(y)),9,c,3)
    cv2.putText(im,f"{i} {s.mode} {s.drift} {st4[0]}",(3,40),0,.5,(255,0,255),2); T.append(cv2.resize(im,(420,420*H//W))); print(i,s.mode,s.drift,st4[0],s.size,s.why[:110])
while len(T)%4: T.append(T[0]*0)
cv2.imwrite(out,np.vstack([np.hstack(T[i:i+4]) for i in range(0,len(T),4)]))
