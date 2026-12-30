"""Draws every plan of the launch skill in the duel copy: blue is the chosen flight, green the one without walls, red areas are taken for solid.
SEED=1 python lab/dev/launch_plans.py <folder>"""
import sys, os; from pathlib import Path; HERE = Path(__file__).resolve().parent; OUT = sys.argv[1]
src=(HERE / 'launch_duel.py').read_text().split("run('gor'")[0]; sys.argv=['x','90','-','1']; exec(src)
import launch
orig=launch.Launch.plan_flight; n=[0]
def pf(self):
    n[0]+=1; a,m=orig(self); W=self.wall; w=self.targets[0] if self.targets else None
    keep=self.wall,self.blocked,self.done; self.wall,self.blocked,self.done=None,[],[]; b=orig(self); self.wall,self.blocked,self.done=keep
    im=self.eye.img.copy()
    if W is not None: im[W>0]=im[W>0]//2+np.array([0,0,127],np.uint8)
    k=self.eye.k; gx,gy=self.grav()
    for (A,M),c in (((a,m),(255,0,0)),(b,(0,255,0))):
        v=float(self.speed(M))
        for q in np.arange(0,4,.03):
            x,y=self.at[0]+v*math.cos(A)*q+gx*q*q/2,self.at[1]+v*math.sin(A)*q+gy*q*q/2; cv2.circle(im,(int(x/k),int(y/k)),1,c,-1)
    for x,y,r in self.blocked: cv2.circle(im,(int(x/k),int(y/k)),int(r/k),(0,255,255),1)
    for z,p in self.targets: cv2.circle(im,(int(p.x/k),int(p.y/k)),int(p.r/k),(0,0,255),1)
    cv2.imwrite(f'{OUT}/plan{n[0]:02d}.jpg',im); print(n[0],[int(q) for q in self.nudge],[[int(c) for c in q] for q in self.wall_cols]); return a,m
launch.Launch.plan_flight=pf
run("gor", 90, None, int(os.environ.get("SEED", 1)))
