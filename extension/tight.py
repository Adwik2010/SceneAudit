"""Open-loop information requirement. See TIGHT.md for the continuous proof."""
import itertools,sys
from pathlib import Path
import numpy as np
import rooms,doors
from room_blind import locate

def path(s,g,d):
    # The controller has no access to ongoing observations or simulator outcomes.
    edge=d+(15.75 if d<112 else -15.75)
    y=float(s[1])
    commands=[]
    for step in range(1,26):
        target=edge if step<=11 else (edge+(1 if d<112 else -1) if step==12 else g[1])
        dy=float(np.clip(target-y,-5,5))
        y+=dy
        commands.append((1 if s[0]<112 else -1,dy/5))
    return np.array(commands,dtype=np.float32)

def controller(start,goal):
    return path(locate(start),locate(goal),doors.opening(start))

def design(seed=221491,layouts=64):
    rng=np.random.default_rng(seed)
    rows=[]
    for j in range(layouts):
        sign=1 if j%2==0 else -1
        x=112+sign*(rng.integers(58,62)-112)
        xg=112+sign*(rng.integers(196,202)-112)
        s=np.array([[x,h] for h in rng.permutation(rng.integers([87,134],[91,138]))],np.float32)
        g=np.array([[xg,h] for h in rng.permutation(rng.integers([86,134],[91,139]))],np.float32)
        ds=rng.permutation(rng.integers([77,145],[80,148]))
        m=rng.permutation(np.stack([path(a,b,d) for a,b,d in itertools.product(s,g,ds)]))
        for d in ds:
            r=rooms.Room(0,(0.,0.),float(d))
            im=[rooms.render(r,z) for z in [*s,*g]]
            traj=np.stack([[rooms.trajectory(r,a,c) for c in m] for a in s])
            error=np.linalg.norm(traj[:,None]-g[None,:,None,None],axis=-1)/16
            wit=np.zeros((2,2),int)
            for u,v in np.ndindex(2,2):
                act=controller(im[u],im[v+2])
                np.testing.assert_array_equal(act,path(s[u],g[v],d))
                wit[u,v]=np.flatnonzero((act==m).all((1,2)))[0]
                resulting=traj[u,wit[u,v]]
                directed=112+sign*(resulting[:,0]-112)
                assert directed[9]<112<directed[10]
                np.testing.assert_array_equal(directed[[11,24]],[124.5,189.5])
                assert error[u,v,wit[u,v],-1]<1
            assert (error[...,:23]>=1).all()
            rows.append(dict(base=j,door=d,menu=m,init=s,goal=g,witness=wit,
                             terminal=error[...,-1],closest=error.min(-1)))
    return {k:np.stack([v[k] for v in rows]) for k in rows[0]}

def verify(d):
    assert np.array_equal(d['menu'][::2],d['menu'][1::2])
    assert np.abs(d['menu']).max()<=1
    for k in ('closest','terminal'):
        w=(d[k]<1).reshape(-1,2,2,2,8)
        print(k,'winners per case',np.unique(w.sum(-1),return_counts=True))
        assert w.any(-1).all()
        for axis in (1,2,3):
            assert w.sum(axis).max()==1
        assert (np.take_along_axis(d[k],d['witness'][...,None],-1)<1).all()
    # All combinations of x, input y, gap and travel direction. Final x is shared
    # for all targets. The final y leg always has 65 pixels of available motion.
    n=0
    for direction,x,y,d in itertools.product([1,-1],range(58,62),
            [*range(87,91),*range(134,138)],[77,78,79,145,146,147]):
        s=(112+direction*(x-112),y)
        for gy in [*range(86,91),*range(134,139)]:
            g=(112+direction*(201-112),gy)
            r=rooms.Room(0,g,float(d))
            a=path(s,g,d)
            p=rooms.trajectory(r,s,a)
            assert (p[10,0]-112)*direction>0
            assert p[11,0]==112+direction*12.5
            assert p[-1,0]==112+direction*77.5 and p[-1,1]==gy
            assert np.linalg.norm(p[-1]-g)<16
            n+=1
    print(n,'witness checks at the furthest target')

if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    d=design()
    np.savez_compressed(out/'tight.npz',**d)
    verify(d)
