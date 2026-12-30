"""A small scrolling platformer of our own, without a browser, to test harness/side_scroll.py quickly.

    python lab/dev/scroll_sim.py harness 0,1,2,3 60            # score, deaths and processor time for each seed
    python lab/dev/scroll_sim.py harness 1 40 out_folder       # one seed: a line for every decision, and the pictures with what the skill sees

Odd seeds have flat colours, even seeds have textures and hills that slide more slowly. Seeds that divide by 3 make a new level after each death.
Each line: decision, true x, y, speed, on ground, deaths | note | T true creatures | S creatures seen | P jump, gravity | E one-step error of the
model in our own widths and heights | K keys (2 = jump) | error of our place in pixels. Its scores say nothing about real games."""
import sys, random, time
from pathlib import Path
H = sys.argv[1]; sys.path[:0] = [H, str(Path(__file__).resolve().parent.parent)]
import cv2,numpy as np
from agent import Agent
from protocol import Observation,TOOLS,compile_action
T=16
class Game:
    """style 0: textured with parallax hills; 1: flat colours. new: another level after each death."""
    def __init__(s,seed,style=0,new=False,scale=2):
        s.r=random.Random(seed); s.nr=np.random.RandomState(seed); s.style=style; s.new=new; s.scale=scale; s.VW,s.VH=320,240; s.best=0; s.wins=0; s.deaths=0; s.log=[]
        s.art(); s.make(); 
    def art(s):
        n=s.nr
        def tex(c,a,style): t=np.tile(np.array(c,float),(T,T,1)); t+=n.randint(-a,a+1,(T,T,1)) if not style else 0; return np.clip(t,0,255).astype(np.uint8)
        s.dirt=tex((40,90,170),40,s.style); s.dirt[0,:]=s.dirt[:,0]=(20,50,100) if not s.style else s.dirt[1,1]; s.top=s.dirt.copy(); s.top[:5]=(60,190,70); s.top[5]=(20,90,20)
        s.brick=tex((60,120,200),15,s.style); s.brick[::5]=(20,40,80); s.brick[:, ::8]=(20,40,80)
        s.pipe=tex((60,170,40),5,1); s.pipe[:,:3]=(20,70,10); s.pipe[:,6:9]=(150,240,130)
        W,H=640,240; bg=np.zeros((H,W,3),np.uint8); bg[:]=np.array([230,170,110])[None,None]+(np.arange(H)[:,None,None]//8)
        if not s.style:
            for i in range(12): cx=n.randint(0,W); r=n.randint(30,80); cv2.ellipse(bg,(cx,H),(r,r*2),0,0,360,(140+n.randint(-20,20),200,215),-1); [cv2.circle(bg,(cx+n.randint(-r//2,r//2+1),H-n.randint(5,r)),4,(120,180,190),-1) for _ in range(6)]
        s.bg=np.hstack([bg,bg,bg]); s.me=[]
        for f in range(3):
            m=np.zeros((16,12,4),np.uint8); m[0:4,2:10]=(30,30,220,255); m[4:7,3:10]=(150,190,250,255); m[7:12,2:10]=(200,60,30,255); m[8:10,0:12]=(30,30,220,255); m[12:16,[(2,3,8,9),(4,5,6,7),(1,2,9,10)][f]]=(30,60,110,255); s.me.append(m)
        s.foe=[]
        for f in range(2): m=np.zeros((14,14,4),np.uint8); cv2.ellipse(m,(7,6),(6,5),0,0,360,(40,80,140,255),-1); m[4:6,4]=m[4:6,9]=(255,255,255,255); m[10:14,(2 if f else 4):(6 if f else 7)]=(20,20,20,255); m[10:14,(9 if f else 8):(12 if f else 11)]=(20,20,20,255); s.foe.append(m)
    def make(s):
        r=s.r if s.new or not hasattr(s,'seed2') else random.Random(s.seed2)
        if not s.new and not hasattr(s,'seed2'): s.seed2=r.randint(0,10**9); r=random.Random(s.seed2)
        n=s.n=200; h=12; s.g=np.zeros((15,n+20),int); s.foes=[]; x=0
        while x<n+20:
            if x<10: s.g[h:,x]=1; x+=1; continue
            k=r.random()
            if k<.2 and x<n-6: x+=r.randint(2,3); 
            elif k<.35: h=min(13,max(8,h+r.randint(-2,3)))
            elif k<.5 and x<n-6: p=r.randint(1,2); s.g[h:,x:x+4]=1; s.g[h-p:h,x+1:x+3]=3; x+=4
            elif k<.7: w=r.randint(3,7); s.g[h:,x:x+w]=1; s.g[max(0,h-4),x:x+w]=2; x+=w
            elif k<.9: w=r.randint(4,8); s.g[h:,x:x+w]=1; s.foes.append([ (x+w-1)*T, h*T-14, -.8, True]); x+=w
            for q in range(r.randint(2,5)):
                if x<n+20: s.g[h:,x]=1; x+=1
        s.x,s.y,s.vx,s.vy=40.,(12*T-16.),0.,0.; s.gr=True; s.jt=0; s.may=True; s.black=0; s.t=0; s.cam=0; s.left=False
    def solid(s,x,y,w=12,h=16):
        x0,x1,y0,y1=int(x//T),int((x+w-1)//T),int(y//T),int((y+h-1)//T); 
        return any(0<=j<15 and 0<=i<s.g.shape[1] and s.g[j,i] for i in range(x0,x1+1) for j in range(max(0,y0),y1+1)) or x<0
    def tick(s,keys):   # 30 a second
        s.t+=1
        if s.black: 
            s.black-=1
            if not s.black: s.make()
            return
        d=('ArrowRight' in keys)-('ArrowLeft' in keys); a=1.0 if 'a' in keys else .6; s.vx+=d*a; j='s' in keys
        if d: s.left=d<0
        if j and s.gr and s.may: s.jt=7; s.may=False
        if j and s.jt>0: s.vy=-s.jt*1.9 if s.jt<7 else -13; s.vy=max(s.vy,-9); s.jt-=1
        else: s.jt=0
        if not j: s.may=True
        s.vx*=.89; s.vy=s.vy*.85+ (0 if s.jt else 3*.6) if True else 0
        n=max(1,int(abs(s.vx))+1)
        for _ in range(n):
            if s.solid(s.x+s.vx/n,s.y): s.vx=0; break
            s.x+=s.vx/n
        s.gr=False; n=max(1,int(abs(s.vy))+1)
        for _ in range(n):
            if s.solid(s.x,s.y+s.vy/n): 
                if s.vy>0: s.gr=True
                s.vy=0; s.jt=0; break
            s.y+=s.vy/n
        for f in s.foes:
            if not f[3] or abs(f[0]-s.x)>260: continue
            if s.solid(f[0]+f[2],f[1],14,14) or not s.solid(f[0]+f[2],f[1]+2,14,14): f[2]=-f[2]
            else: f[0]+=f[2]
            if abs(f[0]+7-s.x-6)<12 and f[1]-s.y<15 and s.y-f[1]<13:
                if s.vy>0 and s.y+16<f[1]+10: f[3]=False; s.vy=-7
                else: return s.die('foe')
        s.best=max(s.best,s.wins*100+min(99,100*s.x/(s.n*T)))
        if s.x>s.n*T: s.wins+=1; s.best=max(s.best,s.wins*100); s.black=20; s.log.append(('win',round(s.t/30))); s.seed2=s.r.randint(0,10**9)
        elif s.y>250: s.die('fell')
        s.cam=min(max(0,s.x-160),s.n*T+320-s.VW)
    def die(s,why): s.deaths+=1; s.log.append((why,round(s.x/T))); s.black=25
    def draw(s):
        if s.black and s.black<15: im=np.zeros((s.VH,s.VW,3),np.uint8)
        else:
            c=int(s.cam); im=s.bg[:, (c//3)%640:(c//3)%640+s.VW].copy()
            for i in range(c//T,(c+s.VW)//T+1):
                for j in range(15):
                    g=s.g[j,i] if i<s.g.shape[1] else 0
                    if g: t=[None,s.top if j==0 or s.g[j-1,i]!=1 else s.dirt,s.brick,s.pipe][g]; X=i*T-c; a,b=max(0,X),min(s.VW,X+T); im[j*T:j*T+T,a:b]=t[:,a-X:b-X] if b>a else im[j*T:j*T+T,a:b]
            def spr(m,x,y):
                for q in range(m.shape[0]):
                    for p in range(m.shape[1]):
                        if m[q,p,3] and 0<=y+q<s.VH and 0<=x+p<s.VW: im[y+q,x+p]=m[q,p,:3]
            for f in s.foes:
                if f[3] and -20<f[0]-c<330: spr(s.foe[s.t//5%2],int(f[0]-c),int(f[1]))
            m=s.me[2 if not s.gr else (s.t//3%2 if abs(s.vx)>.3 else 0)]; spr(m[:,::-1] if s.left else m,int(s.x-c),int(s.y))
        im=cv2.resize(im,None,fx=s.scale,fy=s.scale,interpolation=cv2.INTER_NEAREST); return cv2.imencode('.jpg',im,[1,75])[1].tobytes()
def run(seed,style,new,secs,rec=None):
    g=Game(seed,style,new); a=Agent(); W,Hh=g.VW*2,g.VH*2; info={"description":"Run and jump through long side-on levels to the exit at the right end. Landing on most enemies beats them.","controls":"Left and right arrows move. S jumps, higher when held. Hold A to go faster.","width":W,"height":Hh}
    st=(frozenset(),frozenset(),0,0); pend=None; prog=[]; ms=[]; notes=[]
    for k in range(int(secs*5)):
        img=g.draw(); 
        if pend is not None and pend.tool!='skip': prog=compile_action(pend,st,W,Hh)
        t0=time.process_time(); pend=a.step(Observation(img,k*.2,{**info,"remaining_s":secs-k*.2},[],[],{}),TOOLS); ms.append(1000*(time.process_time()-t0))
        sk=a.skill; 
        notes.append((k,round(g.x/T,1),round(g.y/T,1),round(g.vx*30/T,1),g.gr,g.deaths,a.note[12:75], 'T',[(round((f[0]-g.x)/T,1),round((f[1]-2-g.y)/T,1),round(f[2]*30/T,1)) for f in g.foes if f[3] and abs(f[0]-g.x)<130], 'S',[(round((f[0]-sk.me[0])*sk.eye.k/2/T,1),round((f[1]-sk.me[1])*sk.eye.k/2/T,1),round(f[4]*sk.eye.k/2/T,1),f[6]) for f in getattr(sk,'foes',[]) if sk.me and abs(f[0]-sk.me[0])*sk.eye.k/2<130],'P',round(sk.phys['jump']/sk.size[1],1) if getattr(sk,'phys',None) and sk.size else 0,round(sk.phys['g']/sk.size[1]) if getattr(sk,'phys',None) and sk.size else 0,'E',tuple(round(float(q),2) for q in getattr(sk,'err',(0,0))),'K',[(d*1)*(2 if j else 1) for d,j in getattr(sk,'sent',[])], None if not getattr(sk,'me',None) else (round((sk.me[0]-sk.ox)*sk.eye.k/2-(g.x-int(g.cam)),1),round((sk.me[1]-sk.oy)*sk.eye.k/2-g.y,1))))
        if rec:
            im=cv2.imdecode(np.frombuffer(img,np.uint8),1)
            for x,y,c in (sk.marks() if hasattr(sk,'marks') else []): cv2.circle(im,(int(x),int(y)),9,c,3)
            if getattr(sk,'mask',None) is not None and sk.mine: mk=cv2.resize(sk.mask,(W,Hh),interpolation=cv2.INTER_NEAREST); im[mk>0]=im[mk>0]//2+np.array([0,0,127],np.uint8)
            cv2.imwrite(f"{rec}/{k:05d}.jpg",im)
        for f in range(4):
            if prog: st=prog.pop(0)
            for _ in range(2 if f%2==0 else 1): g.tick(st[0])
    ms.sort(); return round(g.best,1),g.deaths,g.log,ms[len(ms)//2],ms[int(.95*len(ms))],notes
if __name__=='__main__':
    seeds=[int(v) for v in sys.argv[2].split(',')]; secs=float(sys.argv[3]); rec=sys.argv[4] if len(sys.argv)>4 else None; tot=[]
    for s in seeds:
        b,d,l,p,q,n=run(s,s%2,s%3==0,secs,rec); tot.append(b); print(f"seed {s} style {s%2} score {b} deaths {d} ms {p:.0f}/{q:.0f} {l[:12]}",flush=True)
        if len(seeds)==1:
            for v in n: print(*v)
    print('MEAN',round(sum(tot)/len(tot),1))
