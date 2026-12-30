"""Same 50 actions and one refresh at step 25. Controlled scenes, not archive starts."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from training_check import save
import rooms, doors
from room_blind import locate

def steer(s,g,door,steps=50):
    # Constant horizontal velocity. Aim at the inner edge, then toward the target.
    v=1 if s[0]<112 else -1
    if door==49:
        at=19 if s[1]<112 else 30
        wp=64
    else:
        at=19
        wp=door+(15 if door<112 else -15)
    cmd=np.zeros((steps,2),np.float32)
    cmd[:,0]=v
    y=float(s[1])
    for t in range(steps):
        change=np.clip((wp if t<at else g[1])-y,-5,5)
        cmd[t,1]=change/5
        y+=change
    return cmd

def rgb(start,goal):
    return steer(locate(start),locate(goal),doors.opening(start))

def refresh_only_a(sign):
    # Both starts get the same first command. At t=1 an observation separates them.
    return np.array([sign,-1],np.float32)

def panels():
    for v in [1,-1]:
        def pos(x,y):return (112+v*(x-112),y)
        for a,D,y,gy in product(range(21,27),[202,203],[21,22,201,202,203],[177,178]):
            yield 'start',pos(a,y),pos(D,gy),49
        for y,gy,opening in product(range(110,115),[*range(38,43),*range(182,187)],
                                     [*range(35,40),*range(185,190)]):
            yield 'map_goal',pos(21,y),pos(203,gy),opening

def check(out):
    rec=[]
    for kind,s,g,door in panels():
        r=rooms.Room(0,g,door)
        cmd=rgb(rooms.render(r,s),rooms.render(r,g))
        assert np.array_equal(cmd,steer(s,g,door))
        traj=rooms.trajectory(r,s,cmd)
        ok=np.linalg.norm(traj-g,axis=1)<16
        assert ok[-1] and not ok[:25].any()
        v=1 if s[0]<112 else -1
        cross=np.flatnonzero(traj[:,0]>=112 if v>0 else traj[:,0]<112)[0]+1
        if kind=='start':
            assert (cross<=19 if s[1]<112 else cross==30)
        else:
            assert cross==19 and not ok[:32].any()
        rec.append(dict(panel=kind,x=s[0],y=s[1],goal_x=g[0],goal_y=g[1],door=door,
                        first_cross=int(cross),first_hit=int(np.flatnonzero(ok)[0]+1),terminal=int(ok[-1])))
    save(out,'feedback.csv',rec)
    for label in ['start','map_goal']:
        val=[x['first_hit'] for x in rec if x['panel']==label]
        print(label,len(val),min(val),max(val))
    # Count bounds with conservative error allowance for unsnapped components.
    b=5.00001
    negatives=int(np.ceil((201-64.75)/b))
    later=int(np.ceil((177-16-64.75)/b))
    positives=int(np.ceil((177-16-22)/b))
    assert (negatives,later,positives)==(28,20,28)
    assert negatives+later-25+positives-25>25
    assert 21+18*b<112 and 124.5+12*b<203-16
    assert 39+15.75+11*b < 185-15.75-11*b
    assert (182-42)-32>17*b
    # A single observation after action one defeats the common-prefix argument.
    for v in [-1,1]:
        g=(112+v*91,178)
        for y in [21,203]:
            s=(112-v*91,y)
            spec=rooms.Room(0,g,49)
            prefix=refresh_only_a(v)
            obs=rooms.trajectory(spec,s,[prefix])[0]
            a=steer(s,g,49)
            if obs[1]<112:
                assert obs[1]==21
                a[0]=prefix
                a[1:19,1]=0
                a[1:9,1]=1
                a[9,1]=.6
            assert np.all(a[0]==prefix)
            assert np.linalg.norm(rooms.trajectory(spec,s,a)[-1]-g)<16
    print('One-step feedback counterexample verified.')

def sensitivity():
    # All 23,040 tight configurations. Directed y points from the nearer door to the farther wall.
    total=0
    for v,a,D,sy,gy,d in product([1,-1],range(58,62),range(196,202),
            [*range(87,91),*range(134,138)],[*range(86,91),*range(134,139)],[77,78,79,145,146,147]):
        s=(112+v*(a-112),sy)
        g=(112+v*(D-112),gy)
        r=rooms.Room(0,g,d)
        flip=1 if d<112 else -1
        # x direction from the goal, no start information.
        y=71
        increments=[-5]*21+[5]*9+[0]*2
        for _ in range(18):
            dy=max(-5,min(5,112+flip*(gy-112)-y))
            y+=dy
            increments.append(dy)
        m=np.array([[0 if j<21 else v,flip*dy/5] for j,dy in enumerate(increments)],np.float32)
        p=rooms.trajectory(r,s,m)
        assert np.linalg.norm(p[46]-g)<16
        # x direction and initial y from start, no goal information.
        y=112+flip*(sy-112)
        m=np.zeros((50,2),np.float32)
        m[:,0]=v
        for j in range(50):
            dest=92 if j<11 else 97 if j<25 else 127
            dy=max(-5,min(5,dest-y))
            m[j,1]=flip*dy/5
            y+=dy
        p=rooms.trajectory(r,s,m)
        assert (np.linalg.norm(p[[24,30]]-g,axis=1)<16).any()
        total+=1
    print(total,'earlier tight tuples solved without start and separately without goal')

if __name__=='__main__':
    check(Path(sys.argv[1]))
    sensitivity()
