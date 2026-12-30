"""A copy of the rules of 'launch the thing at the cloud' with a following camera, for practice without a browser."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent
exec((HERE / 'launch_toy.py').read_text().split("V = dict(")[0])
class Uni:
    kind='side'; mode='uni'
    def __init__(s, seed=0, W=1280, H=720): s.W,s.H=W,H; s.rng=random.Random(seed); s.hits=s.shots=0; s.lv=0; s.intro=True; s.was=False; s.new()
    def new(s):
        W,H=s.W,s.H; s.S=.82*H; s.o=(max(.22*W,.34*H),s.S); s.p=list(s.o); s.v=None; s.k=0; s.over=False; s.aim=None; s.trail=[]; r=s.rng.random; t=W-s.o[0]
        if s.hits<3: e=[min(.85*t,280+40*r()),min(1400,t*(.8+.15*r())),min(1400,t*(1.05+.15*r()))][s.hits]; n=[130,200,320][s.hits]
        else: e=min(1400,max(300,min(t,700)*(.3+1.7*r()))); n=min(500,.65*H)
        s.tgt=(s.o[0]+e,s.S-(50+r()*(n-50))); s.tr=46
    def draw(s):
        W,H=s.W,s.H; im=np.zeros((H,W,3),np.uint8); im[:]=np.linspace(0,1,H)[:,None,None]*np.array([-20,30,60])+np.array([255,205,160]); S=int(s.S); im[S:]=(184,232,191); k=s.k
        for i in range(-2,12): cv2.circle(im,(int(i*170-.32*k%170),S-60-(i*37)%50),26,(235,245,255),-1)
        tx,ty=int(s.tgt[0]-k),int(s.tgt[1])
        for a,b,r in ((-18,5,20),(0,-8,26),(20,5,20),(0,13,23)): cv2.circle(im,(tx+a,ty+b),r,(255,255,255),-1); cv2.circle(im,(tx+a,ty+b),r,(200,175,150),2)
        for a,b in zip(s.trail,s.trail[1:]):
            for j,c in enumerate([(59,59,255),(59,157,255),(59,226,255),(110,255,59),(255,179,59)]): cv2.line(im,(int(a[0]-k),int(a[1]+j*5-10)),(int(b[0]-k),int(b[1]+j*5-10)),c,5)
        if not s.over:
            x,y=int(s.p[0]-k),int(s.p[1]); cv2.rectangle(im,(x-5,y-30),(x+62,y+2),(54,32,26),-1); cv2.rectangle(im,(x-2,y-28),(x+58,y-2),(255,255,255),-1); cv2.rectangle(im,(x+45,y-68),(x+80,y-40),(255,250,250),-1); cv2.rectangle(im,(x-25,y-30),(x-5,y-8),(111,59,255),-1)
            for q in (6,16,42,54): cv2.rectangle(im,(x+q,y-2),(x+q+7,y+14),(240,195,201),-1)
        if s.aim: cv2.line(im,(int(s.o[0]),int(s.o[1])),(int(s.o[0]+80*math.cos(s.a)),int(s.o[1]+80*math.sin(s.a))),(120,60,80),4)
        cv2.putText(im,f"tries {s.shots} lvl {s.hits//3+1} {s.hits%3}/3",(500,35),0,.7,(58,42,42),2)
        if s.over: cv2.putText(im,"Missed..." if not s.won else "Made it!",(W//2-50,int(.3*H)),0,.8,(90,60,190),2)
        if s.intro: im=cv2.addWeighted(im,.45,np.full_like(im,255),.55,0); cv2.putText(im,"Unicorn Launch - tap to start",(W//2-200,220),0,1,(60,40,40),2)
        return im
    def frame(s,keys,btn,x,y):
        down='left' in btn; press=down and not s.was; rel=s.was and not down; s.was=down
        if s.intro:
            if press: s.intro=False
            return
        if s.over:
            if press: s.shots+=1; s.new()
            return
        if s.v is None:
            if press: s.aim=True
            if s.aim:
                dx,dy=x-(s.p[0]-s.k),y-s.p[1]; n=.28*min(s.W,s.H); s.a=max(.92*-math.pi,min(-.08*math.pi,math.atan2(dy,dx))); s.pw=min(math.hypot(dx,dy),n)/n
                if rel:
                    s.aim=None
                    if s.pw>=.08: q=600+900*s.pw; s.v=[math.cos(s.a)*q,math.sin(s.a)*q]
            return
        if press: s.v[1]-=480
        for _ in range(3):
            dt=1/60; s.v[1]+=1400*dt; s.p[0]+=s.v[0]*dt; s.p[1]+=s.v[1]*dt; s.trail=(s.trail+[tuple(s.p)])[-200:]; s.k=max(0,s.k+(s.p[0]-.3*s.W-s.k)*min(1,6*dt)); rot=.28*math.atan2(s.v[1],s.v[0]); ax,ay=s.p; bx,by=ax+91*math.cos(rot)+68*math.sin(rot),ay+91*math.sin(rot)-68*math.cos(rot)
            f=max(0,min(1,((s.tgt[0]-ax)*(bx-ax)+(s.tgt[1]-ay)*(by-ay))/((bx-ax)**2+(by-ay)**2)))
            if math.hypot(s.tgt[0]-ax-f*(bx-ax),s.tgt[1]-ay-f*(by-ay))<s.tr+16: s.over=True; s.won=True; s.hits+=1; return
            if s.p[1]>s.S+20 or s.p[0]<-60 or s.p[0]>s.tgt[0]+s.W: s.over=True; s.won=False; return
src=(HERE / 'launch_toy.py').read_text(); src="V = dict("+src.split("V = dict(")[1].split("if __name__")[0]; exec(src)
import json; g=json.load(open(ROOT / 'games/added/unicornlauncher.json')); BR['uni']=(g['description'],g['controls'])
Toy=lambda seed=0,**k: Uni(seed); V={'uni':{}}
run('uni',float(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 and sys.argv[2]!='-' else None,int(sys.argv[3]) if len(sys.argv)>3 else 0)
