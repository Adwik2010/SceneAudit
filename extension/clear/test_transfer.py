"""Replay V010 controllers with v0.8 CLEAR physics and the published 100-row lists."""
from pathlib import Path
import sys,json
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
sys.path.insert(0,str(here))
import topology as t
import room_blind as rb
from delay.policy import plan
from training_check import save
geom=t.canonical_tworoom_geometry()

def score(start,goal,acts,strict):
    assert geom.is_cross_room(start,goal)
    q=start.copy()
    valid=t.point_is_clear(geom,start) and t.point_is_clear(geom,goal)
    crossed=False
    assert valid
    first=0
    for i,action in enumerate(acts,1):
        p=q
        dest=p+np.clip(action,-1,1).astype('f')*5
        motion=t.resolve_motion(geom,p,dest)
        q=np.array(motion.position,dtype='f')
        if strict:
            check=t.check_route_segment(geom,p,q)
            valid=valid and check.valid
            c=geom.crossing_coordinate(p,q)
            crossed=crossed or (c is not None and geom.crossing_has_full_clearance(c))
        if strict:
            ok=valid and crossed and geom.room_side(q)==geom.room_side(goal) and np.linalg.norm(q-goal)<8
        else:
            ok=np.linalg.norm(q-goal)<16
        if ok and not first:first=i
    return first,int(ok)

def check(out):
    batch=np.load(here/'inputs.npz')
    s,g,xy,rows,ep,names,demo=[batch[k] for k in ('start','goal','xy','rows','ep','names','demo')]
    assert len(s)==600 and len(np.unique(rows))==484 and len(np.unique(ep))==390
    opt=json.loads((rb.OUT/'policy.json').read_text())
    def pixel(p):
        return rb.locate(rb.rooms.render(rb.rooms.Room(0,(0.,0.)),p))
    assert np.array_equal(np.array([pixel(p) for p in g]),xy)
    for p in s:
        assert np.array_equal(np.asarray(t.resolve_motion(geom,p,p).position,'f'),p)
    observed=np.array([pixel(p) for p in s])
    zero=np.zeros_like(demo)
    policies={'fixed':np.broadcast_to(rb.act_blind(opt),(len(s),50,2)),
              'goal':rb.goal_policy(xy,opt),
              'delay':np.concatenate([zero,plan(observed,xy)],1),
              'privileged':np.concatenate([zero,demo],1)}
    opt['door'][-1]=0
    policies['center']=rb.goal_policy(xy,opt)
    records=[]
    for policy,controls in policies.items():
        assert np.isfinite(controls).all() and np.max(abs(controls))<=1
        for name in sorted(set(names)):
            rec=[]
            for k in np.flatnonzero(names==name):
                hit,end=score(s[k],g[k],controls[k],name.startswith('strict'))
                rec.append(dict(policy=policy,manifest=name,row=int(rows[k]),episode=int(ep[k]),first=hit,terminal=end))
            print(policy,name,sum(x['first']>0 for x in rec),sum(x['terminal'] for x in rec),flush=True)
            records.extend(rec)
    save(out,'clear.csv',records)
if __name__=='__main__':check(Path(sys.argv[1]))
