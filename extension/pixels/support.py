"""Post hoc upper bound from physical rollout of all waypoint proposals."""
from search import tight,propose,np,read_images,rooms,Path,sys,save
def run(out):
    d=tight.design(seed=413936,layouts=64)
    dots,_=read_images(d)
    i,j,h=np.indices((len(dots),2,2)).reshape(3,-1)
    s,g=dots[i,j],dots[i,h+2]
    m=propose(s,g)
    x,y=d['init'][i,j,None,:].transpose(2,0,1)
    goal=d['goal'][i,h]
    gap=d['door'][i,None]
    best=np.full(m.shape[:2],np.inf)
    for a in m.transpose(2,0,1,3):
        left=x<112
        x=np.clip(x+5*a[...,0],21,203)
        y=np.clip(y+5*a[...,1],21,203)
        wall=np.abs(y-gap)>15.75
        x=np.where(left&wall&(x>100),np.float32(99.5),x)
        x=np.where(~left&wall&(x<124),np.float32(124.5),x)
        dist=(x-goal[:,0,None])**2+(y-goal[:,1,None])**2
        best=np.minimum(best,dist)
    for r in range(0,len(s),13):
        for a in [0,80,172,int(np.argmin(best[r]))]:
            t=rooms.trajectory(rooms.Room(0,(0,0),gap[r,0]),s[r],m[r,a])
            assert ((np.linalg.norm(t-goal[r],axis=1)<16).any())==(best[r,a]<256)
    rows=[]
    for name,v in [('closest',best),('terminal',dist)]:
        ok=v<256
        rows.append(dict(metric=name,solvable=int(ok.any(1).sum()),n=len(s),hits=int(ok.sum()),
                         plans=ok.size))
    save(out,'waypoints.csv',rows)
    print(rows)
if __name__=='__main__':run(Path(sys.argv[1]))
