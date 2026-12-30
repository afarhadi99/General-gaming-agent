from sim import *
import drive
mode=sys.argv[1]; secs=float(sys.argv[3])
for sd in sys.argv[2].split(','):
    G_=[None]; of=drive.Drive.follow
    def follow(self,seen,t,dt):
        of(self,seen,t,dt)
        g=G_[0]
        if g: 
            if 'V' in mode: self.V=max(1.,g.v_/g.pz)
            if 'O' in mode:
                self.things=[]
                for c in g.cars:
                    z=((c["z"]-g.pos)%g.L)/g.pz
                    if .5<z<25: o=drive.Thing(c["o"],c["w"]/2,z,c["v"]/g.pz,.1,t); o.age=5; self.things.append(o)
    drive.Drive.follow=follow
    ov_=drive.Drive.speed
    if 'V' in mode:
        def speed(self,votes,L,seen):
            self.V=max(1.,G_[0].v_/G_[0].pz); self.Vtop=max(self.V,.999*self.Vtop)
        drive.Drive.speed=speed
    ol=drive.Drive.learn
    if 'T' in mode:
        def learn(self,u,dt): self.gain=2*max(.1,G_[0].v_/12000) if G_[0] else 1; self.tau=.333
        drive.Drive.learn=learn
    os_=drive.Drive.shape
    if 'K' in mode:
        def shape(self,mx,my):
            u,k=os_(self,mx,my); g=G_[0]
            return u,np.array([g.c[(int(g.pos/200)+int(z*g.pz/200))%g.N]*(g.pz/200)**2/g.v["rw"] for z in drive.KNOTS]) if g else k
        drive.Drive.shape=shape
    def hook(g,a,t,j): G_[0]=g
    g=Game(int(sd),sys.argv[4] if len(sys.argv)>4 else "fast"); G_[0]=g
    g,a,ms=play(int(sd),secs,sys.argv[4] if len(sys.argv)>4 else "fast",hook,game=g)
    ev=[e for i,e in enumerate(g.log) if i==0 or e[0]-g.log[i-1][0]>.3]
    print(mode,sd,"dist/min",round(g.dist/100/secs*60),"off",round(g.off,1),len(ev),"tree",sum(e[1]=="tree" for e in ev),"cam",round(a.skill.slope or 0,2),round(a.skill.wide or 0),"th",a.skill.th.round(2),ev[:7],flush=True)
    drive.Drive.follow=of; drive.Drive.speed=ov_; drive.Drive.learn=ol; drive.Drive.shape=os_
