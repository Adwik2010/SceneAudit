"""Post-review sensitivity for the tight family. Run from the toolkit root."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rooms

def route(s,g,top=77.5,bottom=147.5,uniform=False):
    # Optional uniform timing uses fixed waypoints 92,132,127 for all gaps.
    a,b=(92,132) if uniform else (top+15.5,bottom-15.5)
    n=int(np.ceil((b-a)/5))
    y=float(s[1])
    commands=[]
    for t in range(1,36):
        target=(a if t<=11 else b if t<=13+n else
                (127 if uniform else b-1) if t==14+n else g[1])
        dy=float(np.clip(target-y,-5,5))
        commands.append([1 if s[0]<112 else -1,dy/5])
        y+=dy
    return np.array(commands,np.float32)

def minimum(top,bottom,D):
    n=np.ceil((np.asarray(bottom)-top-31.5)/5).astype(int)
    return 14+n+np.floor((D-16-124.5)/5).astype(int)+1

def check():
    # Full product. Integer recurrence in half-pixels, two doors and one shared plan.
    cases=np.indices([2,4,6,8,10,3,3]).reshape(7,-1).astype(np.int32)
    v,a,D,lo,hi,top,bottom=cases
    sign=1-2*v
    a=a+58
    D=D+196
    top=top+77
    bottom=bottom+145
    sy=np.array([*range(87,91),*range(134,138)])[lo]
    gy=np.array([*range(86,91),*range(134,139)])[hi]
    gaps=2*np.stack([top,bottom])
    lim=minimum(top,bottom,D)
    assert set(lim)=={33,34,35}
    for uniform in [False,True]:
        A,B=(184,264) if uniform else (2*top+31,2*bottom-31)
        n=(B-A+9)//10
        x=np.tile(224+sign*(2*a-224),(2,1))
        y=2*sy
        G=224+sign*(2*D-224)
        ever=np.zeros_like(x,bool)
        for t in range(1,36):
            waypoint=np.where(t<=11,A,np.where(t<=13+n,B,np.where(t==14+n,254 if uniform else B-2,2*gy)))
            y=y+np.clip(waypoint-y,-10,10)
            left=x<224
            x=np.clip(x+10*sign,42,406)
            wall=2*abs(y-gaps)>63
            x=np.where(left&wall&(x>200),199,x)
            x=np.where(~left&wall&(x<248),249,x)
            hit=(x-G)**2+(y-2*gy)**2<32**2
            ever|=hit
            assert not (ever.all(0)&(t<lim)).any()
            if not uniform:assert np.array_equal(hit.all(0),t>=lim)
            if t==35:assert hit.all()
            if t in (33,34,35) and not uniform:
                print('horizon',t,'both possible on',hit.all(0).sum(),'of',len(D),'parameter tuples')
        print('uniform' if uniform else 'pair specific','all tuples verified')
    # Cross-check with the float32 adapter for both displayed and reflected instances.
    data=np.load(Path(__file__).resolve().parent/'ordering/tight.npz')
    counts=np.zeros(3,int)
    for i in range(0,len(data['door']),2):
        d1,d2=sorted(data['door'][i:i+2])
        for start in data['init'][i]:
            for goal in data['goal'][i]:
                dst=int(goal[0] if start[0]<112 else 224-goal[0])
                h=minimum(d1,d2,dst)
                counts+=np.arange(33,36)>=h
                for uniform in [False,True]:
                    m=route(start,goal,d1,d2,uniform)
                    p=np.stack([rooms.trajectory(rooms.Room(0,(0.,0.),g),start,m) for g in (d1,d2)])
                    win=np.linalg.norm(p-goal,axis=-1)<16
                    assert win[:,34].all()
                    if not uniform:
                        assert win[:,h-1].all() and not win[:,:h-1].any(1).all()
    print('tight, hits of 512, at 33/34/35',counts+256)
if __name__=='__main__':check()
