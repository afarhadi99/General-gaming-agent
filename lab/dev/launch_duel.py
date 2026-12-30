"""The rules of the two-gorilla throwing game redrawn with OpenCV, for practice without a browser."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent
exec((HERE / 'launch_toy.py').read_text().split("V = dict(")[0])
class Gor:
    kind='side'; mode='gor'
    def __init__(s, seed=0, W=960, H=640): s.W,s.H=W,H; s.rng=random.Random(seed); s.hits=s.shots=0; s.lost=0; s.th=0; s.was=False; s.newgame(); s.mouse=(0,0)
    def newgame(s):
        r=s.rng.random; s.wind=-10+20*r(); s.cur=1; s.round=1; s.phase='aim'; s.holes=[]; s.b=[]; s.bg=[]; x=-300; s.u=(0,0); s.drag=None; s.menu=False; s.wait=0; s.banner=True
        for i in range(17): w=60+50*r(); s.bg.append((x,w,(20+130*r()) if i<4 or i>=13 else 80+270*r())); x+=w+4
        x=0
        for i in range(8): w=80+50*r(); s.b.append((x,w,30+120*r() if i<=1 or i>=6 else 40+260*r(),[r()<.33 for _ in range(50)])); x+=w+4
        s.sc=min(s.W/(x-4),s.H/500); s.sh=(s.W-(x-4)*s.sc)/2 if s.W/(x-4)>s.H/500 else 0; s.init()
    def init(s): b=s.b[1] if s.cur==1 else s.b[-2]; s.p=[b[0]+b[1]/2+(-28 if s.cur==1 else 28),b[2]+107]; s.v=None; s.home=tuple(s.p)
    def P(s,x,y): return (int(round(x*s.sc+s.sh)),int(round(s.H-y*s.sc)))
    def draw(s):
        W,H=s.W,s.H; im=np.zeros((H,W,3),np.uint8); im[:]=np.linspace(0,1,H)[:,None,None]*np.array([9,8,7])+np.array([133,186,248])
        ov=im.copy(); cv2.circle(ov,s.P(300,350),int(60*s.sc),(255,255,255),-1); im=cv2.addWeighted(ov,.6,im,.4,0); sky=im.copy()
        for x,w,h in s.bg: cv2.rectangle(im,s.P(x,h),s.P(x+w,0),(133,114,148),-1)
        back=im.copy()
        for x,w,h,l in s.b:
            cv2.rectangle(im,s.P(x,h),s.P(x+w,0),(104,60,74),-1); n=int((w-15)//25)
            for f in range(int(math.ceil((h-15)/27))):
                for q in range(n):
                    if l[(f*n+q)%50]: cv2.rectangle(im,s.P(x+15+q*25,h-15-f*27),s.P(x+25+q*25,h-27-f*27),(162,182,235),-1)
        m=np.zeros((H,W),np.uint8)
        for x,y in s.holes: cv2.circle(m,s.P(x,y),int(18*s.sc),1,-1)
        im[m>0]=back[m>0]
        for who,b in ((1,s.b[1]),(2,s.b[-2])):
            ox,oy=b[0]+b[1]/2,b[2]; pts=np.array([s.P(ox+a,oy+c) for a,c in ((0,15),(-7,0),(-20,0),(-17,18),(-20,44),(-11,77),(0,84),(11,77),(20,44),(17,18),(20,0),(7,0))]); cv2.fillPoly(im,[pts],(0,0,0))
            for sd in (-1,1):
                up=(s.phase=='aim' and s.cur==who and ((who==1)==(sd==-1))); e=(28*sd-(s.u[0]/6.25 if up else 0),(107+(-s.u[1]/6.25) if up else 12)); c=(44*sd,63 if up else 45); q=[]
                for i in range(9): t=i/8; q.append(s.P(ox+(1-t)**2*14*sd+2*t*(1-t)*c[0]+t*t*e[0],oy+(1-t)**2*50+2*t*(1-t)*c[1]+t*t*e[1]))
                cv2.polylines(im,[np.array(q)],False,(0,0,0),int(18*s.sc))
            cv2.circle(im,s.P(ox,oy+63),int(9*s.sc),(211,211,211),-1)
        s.th+=.05*s.wind; lb=s.b[-1]; c=(int((lb[0]+lb[1]/2)*s.sc+s.sh),int(H-lb[2]*s.sc-150*s.sc)); ov=im.copy(); cv2.line(ov,c,(c[0],int(H-lb[2]*s.sc)),(255,255,255),5)
        for i in range(3): a=s.th+i*2.09; cv2.line(ov,c,(int(c[0]+80*s.sc*math.cos(a)),int(c[1]+80*s.sc*math.sin(a))),(255,255,255),8)
        im=cv2.addWeighted(ov,.5,im,.5,0)
        if s.phase!='won': 
            x,y=s.p; 
            if s.phase=='aim' and s.cur==1: x-=s.u[0]/6.25; y-=s.u[1]/6.25; 
            if s.phase=='aim' and s.cur==1 and s.drag: cv2.line(im,s.P(x,y),s.P(x+s.u[0],y+s.u[1]),(240,240,240),1)
            cv2.circle(im,s.P(x,y),int(6*s.sc),(255,255,255),-1)
        T=lambda t,x,y,z=.45,c=(255,255,255): cv2.putText(im,t,(x,y),0,z,c,1,cv2.LINE_AA)
        T('Player',18,38);T('Computer',890,38);T('Angle: %d'%(math.degrees(math.atan2(s.u[1],s.u[0]+1e-6))),18,64);T('Velocity: %d'%math.hypot(*s.u),18,87);T('New Game v',718,37);T('Dark Mode',790,37)
        if s.banner: T('Player vs. Computer',369,264);T('Drag the bomb to aim!',369,300,.8)
        if s.phase=='won':
            im[170:470,250:710]=cv2.addWeighted(im[170:470,250:710],.1,np.full((300,460,3),255,np.uint8),.9,0); T('%s won!'%s.who,390,240,1.,(0,0,0));T('Learn How to Code This Game with Plain JavaScript',300,300,.4,(0,0,0)); cv2.rectangle(im,(420,400),(530,432),(30,30,30),1); T('New Game v',432,421,.45,(0,0,0))
        if s.menu:
            x,y=s.menu; cv2.rectangle(im,(x,y),(x+125,y+126),(249,249,249),-1)
            for i,t in enumerate(('Single Player','Two-Player','Autoplay')): T(t,x+14,y+27+42*i,.42,(0,0,0))
        return im
    def step(s,dt,sim=None):
        k=dt/.2; v=s.v; v[0]+=s.wind*k; v[1]-=20*k; s.p[0]+=v[0]*k; s.p[1]+=v[1]*k; x,y=s.p
        if y<0 or x<-s.sh/s.sc or x>(s.W-s.sh)/s.sc: return 'miss'
        for a,w,h,_ in s.b:
            if x+4>a and x-4<a+w and y-4<h:
                if any(math.hypot(x-c,y-d)<18 for c,d in s.holes): break
                if sim is None: s.holes.append((x,y))
                return 'miss'
        b=s.b[-2] if s.cur==1 else s.b[1]; ox,oy=x-b[0]-b[1]/2,y-b[2]
        if 0<oy<84 and abs(ox)<20 or 5<oy<60 and abs(ox)<44: return 'hit'
    def frame(s,keys,btn,x,y):
        down='left' in btn; press=down and not s.was; rel=s.was and not down; s.was=down
        # menu
        def inn(r): return r[0]<=x<=r[2] and r[1]<=y<=r[3]
        spots=[(715,22,780,44,(715,44))]+([(420,400,530,432,(420,432))] if s.phase=='won' else [])
        if s.menu:
            mx,my=s.menu
            if inn((mx,my,mx+125,my+126)):
                if rel and y<my+42: s.newgame(); return
                if rel: s.phase='stuck' if False else s.phase
            elif not any(inn(q) for q in spots): s.menu=False
        for q in spots:
            if inn(q): s.menu=q[4]
        if s.phase=='aim' and s.cur==1:
            hx,hy=s.P(*s.home)
            if press and max(abs(x-hx),abs(y-hy))<=15 and math.hypot(x-hx,y-hy)<=15: s.drag=(x,y); s.banner=False
            if s.drag:
                s.u=(-(x-s.drag[0]),y-s.drag[1])
                if rel: s.v=[*s.u]; s.phase='fly'; s.drag=None; s.shots+=1
        elif s.phase=='aim':
            s.wait-=.05
            if s.wait<=0: s.v=list(s.plan); s.phase='fly'
        elif s.phase=='fly':
            for _ in range(30):
                r=s.step(.05/30)
                if r=='miss':
                    if s.cur==1 and __import__('os').environ.get('LOG'): b=s.b[-2]; print('     -> landed',s.P(*s.p),'enemy',s.P(b[0]+b[1]/2,b[2]+40),'wind',round(s.wind,1))
                    s.cur=3-s.cur; s.round+=s.cur==1; s.phase='aim'; s.u=(0,0); s.init()
                    if s.cur==2: s.wait=1.05; s.think()
                    break
                if r=='hit':
                    s.phase='won'; s.who='You' if s.cur==1 else 'Computer'; s.hits+=s.cur==1; s.lost+=s.cur==2; print('     -> HIT by',s.cur) if __import__('os').environ.get('LOG') else 0; break
    def think(s):
        best=(9e9,None); keep=(list(s.p),s.v); e=s.b[1]
        for _ in range(2+3*s.round):
            a=math.radians(-10+100*s.rng.random()); q=40+130*s.rng.random(); s.p=list(s.home); s.v=[-math.cos(a)*q,math.sin(a)*q]; pl=tuple(s.v)
            for _ in range(4000):
                if s.step(.004,1): break
            d=math.hypot(e[0]+e[1]/2-s.p[0],e[2]+30-s.p[1])
            if d<best[0]: best=(d,pl)
        s.p,s.v=list(s.home),None; s.plan=best[1]
src=(HERE / 'launch_toy.py').read_text(); src="V = dict("+src.split("V = dict(")[1].split("if __name__")[0]; exec(src)
import json; g=json.load(open(ROOT / 'games/added/gorillas.json')); BR['gor']=(g['description'],g['controls'])
made=[]
def Toy(seed=0,**k): q=Gor(seed); made.append(q); return q
V={'gor':{}}
run('gor',float(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 and sys.argv[2]!='-' else None,int(sys.argv[3]) if len(sys.argv)>3 else 0); print('lost',made[0].lost)
