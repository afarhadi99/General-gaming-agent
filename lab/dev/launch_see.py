"""python lab/dev/launch_see.py picture.jpg <game> out.jpg: what the launch skill takes for the ball (pink) and the targets (red) in one recorded picture"""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / 'harness'), str(ROOT / 'lab')]
import cv2,numpy as np,json
from agent import Agent
from protocol import Observation,TOOLS
import games
im=cv2.imread(sys.argv[1]); g=games.load()[sys.argv[2]]; w,h=g['viewport']; im=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
A=Agent(); j=cv2.imencode('.jpg',im,[1,75])[1].tobytes()
from skills import Skill
A.new_game(dict(description=g['description'],controls=g['controls'])); A.mode='play'; A.last_t=0
A.eye.see(j,0); s=A.skill; s.look()
import launch
ps=s.parts
for p in ps: cv2.rectangle(im,(int(p.x-p.w/2),int(p.y-p.h/2)),(int(p.x+p.w/2),int(p.y+p.h/2)),(0,200,255) if p.flat else (255,100,0),1)
cv2.circle(im,tuple(int(v) for v in s.at),12,(255,0,255),3)
for i,(w_,p) in enumerate(s.targets[:6]): cv2.circle(im,(int(p.x),int(p.y)),14,(0,0,255),2); cv2.putText(im,f"{i}:{w_:.2f}",(int(p.x)+8,int(p.y)-8),0,.5,(0,0,255),1)
print(s.how,s.golf,s.sign,s.tap,s.at,s.r,[(round(w_,2),int(p.x),int(p.y),int(p.w),int(p.h),p.flat,round(p.round,2),p.text) for w_,p in s.targets[:6]])
cv2.imwrite(sys.argv[3],im)
