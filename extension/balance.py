"""Pair-weighted score and blind control. Use rows from feedback.panels() in order."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
from feedback import panels, rooms, steer, save

def score_start(hits):
    """Score 240 binary predictions in generated A order. No rows may be omitted."""
    cases=[(s,g,d) for kind,s,g,d in panels() if kind=='start']
    h=np.asarray(hits)
    if h.shape!=(len(cases),) or not np.all((h==0)|(h==1)):
        raise ValueError('Expected all 240 binary hits, in canonical start-panel order')
    levels=defaultdict(lambda:[[],[]])
    for (s,g,d),ok in zip(cases,h):
        levels[(s[0],g,d)][int(s[1]>112)].append(int(ok))
    assert len(levels)==48
    pairs=[]
    for low,high in levels.values():
        assert (len(low),len(high))==(2,3)
        pairs.extend(Fraction(a+b,2) for a in low for b in high)
    assert len(pairs)==288
    return sum(pairs)/len(pairs)

def check(out):
    rec=[]
    for kind,s,g,d in panels():
        if kind!='start':continue
        # Each of the 48 settings receives equal mass. So does each band within it.
        n=3 if s[1]>112 else 2
        def hit(a):
            p=rooms.trajectory(rooms.Room(0,g,d),s,a)
            return int((np.linalg.norm(p-g,axis=1)<16).any())
        blind=np.ones((50,2),dtype='f')
        blind[:,0]=1 if g[0]>112 else -1
        blind[:,1]=[-1]*27+[-.7,0,0]+[1]*20
        rec.append(dict(x=s[0],y=s[1],goal_x=g[0],goal_y=g[1],door=d,
                        weight_denominator=96*n,blind=hit(blind),informed=hit(steer(s,g,d))))
    assert sum(Fraction(1,r['weight_denominator']) for r in rec)==1
    for k in ['blind','informed']:
        vals=[r[k] for r in rec]
        w=score_start(vals)
        assert w==sum(Fraction(r[k],r['weight_denominator']) for r in rec)
        assert (sum(vals),w)==((144,Fraction(1,2)) if k=='blind' else (240,Fraction(1)))
        print(k,len(vals),sum(vals),w)
    save(out,'balanced.csv',rec)
if __name__=='__main__':check(Path(sys.argv[1]))
