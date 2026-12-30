"""Exact rational tests for original TwoRoom and a one-step observation boundary."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import numpy as np
import rooms, continuous, feedback, tight, challenge
from room_blind import locate

def fixed(start, commands, door):
    """Independent integer dynamics in twentieths of a pixel. Input is raw command."""
    def exact(v,scale):
        k=round(float(v)*scale)
        assert abs(k-float(v)*scale)<1e-4
        return k
    x,y=[exact(z,20) for z in start]
    out=[]
    for a,b in commands:
        dx,dy=[max(-100,min(100,exact(z,100))) for z in (a,b)]
        dest=max(420,min(4060,x+dx))
        y=max(420,min(4060,y+dy))
        if abs(y-20*door)>315:
            if x>=2240:
                if dest<2480:dest=2490
            elif dest>2000:dest=1990
        x=dest
        out.append((x,y))
    return np.asarray(out,dtype='i8')

def compare(start, cmds, door, target):
    ref=fixed(start,cmds,door)
    r=rooms.Room(0,target,door)
    floating=rooms.trajectory(r,start,cmds)
    np.testing.assert_allclose(ref/20,floating,atol=2e-5,rtol=0)
    ok=((ref-np.array(target)*20)**2).sum(1)<320**2
    assert np.array_equal(ok,np.linalg.norm(floating-target,axis=1)<16)
    return ref/20,ok

def edges():
    xs=[21,99.5,100,105,111.75,112,112.25,119,124,124.5,203]
    ys=[21,33,33.25,33.5,49,64.5,64.75,65,203]
    cmd=list(product([-2,-1,-.05,0,.05,1,2],repeat=2))
    for x,y in product(xs,ys):
        arr=np.array([fixed((x,y),[a],49)[0] for a in cmd])
        r=rooms.Room(0,(170,57),49)
        paths=np.array([rooms.trajectory(r,(x,y),[a])[0] for a in cmd])
        np.testing.assert_array_equal(arr/20,paths)
    assert not rooms.success(r,(154,57))
    assert rooms.success(r,(154.25,57))
    assert not rooms.success(r,(153.75,57))
    print(len(xs)*len(ys)*len(cmd),'one-step comparisons plus strict-radius tests')

def boundary():
    for sy,gy,gx,T in product([57,93],[57,93],[170,171],[25,26]):
        delta,_=continuous.shared((60,sy),(gx,gy),T)
        tests=[]
        for door in [49,101]:
            path,ok=compare((60,sy),delta/5,door,(gx,gy))
            assert ok.any()==ok[-1]
            tests.append(int(ok.any()))
        assert sum(tests)==(1 if (T,gx)==(25,171) else 2)
    print('All 32 free-control witnesses agree')

def refresh():
    # Prefix is independent of the start. One observation after 21 commands
    # distinguishes the cases. Generate each suffix using just that observation.
    for y in [21,203]:
        start=(21,y)
        goal=(203,178)
        prefix=[(1,-1)]*21
        z=fixed(start,prefix,49)[-1]/20
        observed=locate(rooms.render(rooms.Room(0,goal,49),z))
        suffix=([(1,1)]*29 if observed[1]<60 else [(1,-1)]*7+[(1,0)]*2+[(1,1)]*20)
        p,ok=compare(start,prefix+suffix,49,goal)
        assert ok[-1] and p[-1,0]==203
        assert p[-1,1]==(166 if y==21 else 163)
        print('refresh at 21, start y',y,'hit at',int(ok.argmax()+1),'endpoint',p[-1])
    # Count proof for first entry, crossing and final climb with rounding slack.
    speed=F(500001,100000)
    assert 203-27*speed>F(259,4)
    assert 100+2*speed<112
    assert F(259,4)+19*speed<178-16
    assert 21+28*speed<178-16

def panels():
    for kind,s,g,d in feedback.panels():
        path,ok=compare(s,feedback.steer(s,g,d),d,g)
        assert ok[-1]
    print('50-step informed policies verified')

def hide_wall(im):
    # Occlude exactly the entire divider in both images. Dots in the
    # 25-step task are outside this band.
    out=im.copy()
    out[:,107:118,:]=127
    return out

def check_omission():
    cases=tight.design(seed=413936,layouts=64)
    hits=0
    for i in range(0,128,2):
        for s,g in product(cases['init'][i],cases['goal'][i]):
            pairs=[]
            for d in cases['door'][i:i+2]:
                room=rooms.Room(0,g,int(d))
                pairs.append([rooms.render(room,z) for z in (s,g)])
            for view in (0,1):
                a,b=[pair[view] for pair in pairs]
                assert not np.array_equal(a,b)
                assert np.array_equal(hide_wall(a),hide_wall(b))
            cmd=challenge.fixed_wall(*map(hide_wall,pairs[0]))
            for d in cases['door'][i:i+2]:
                _,ok=compare(s,cmd,int(d),g)
                hits+=int(ok.any())
    assert hits==256
    print('Both masked views match byte for byte. Shared plan hits',hits,'of 512.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    edges()
    boundary()
    refresh()
    panels()
    check_omission()
