"""Evaluate distance and route predicates on identical 50-command rollouts."""
from pathlib import Path
import sys, json, csv
import numpy as np
from test_transfer import rb,t,geom,here,save

def path(start,goal,actions):
    q=start.copy()
    valid=True
    crossed=False
    side=geom.room_side(goal)
    first=[0]*4
    for i,a in enumerate(actions,1):
        p=q
        q=np.asarray(t.resolve_motion(geom,p,p+a*5).position,'f')
        valid=valid and t.check_route_segment(geom,p,q).valid
        c=geom.crossing_coordinate(p,q)
        crossed=crossed or (c is not None and geom.crossing_has_full_clearance(c))
        d=np.linalg.norm(q-goal)
        route=valid and crossed and side==geom.room_side(q)
        ok=(d<16,d<8,d<16 and route,d<8 and route)
        for j,b in enumerate(ok):
            if b and not first[j]:first[j]=i
    return first+[int(ok[0]),int(ok[3])]

fields=['hit16','hit8','legal16','strict','last16','last_strict']
def get():
    d=np.load(here/'census.npz')
    s,g,xy,rows,ep,m=[d[k] for k in ('start','goal','xy','rows','ep','moderate')]
    assert len(rows)==8325 and m.sum()==8294 and len(np.unique(rows))==len(rows)
    assert np.array_equal(m,np.linalg.norm(s-g,axis=1)>=16)
    ref=np.load(here/'inputs.npz')
    for k in ['start','goal','xy','rows','ep']:
        assert np.array_equal(d[k][np.searchsorted(rows,ref['rows'])],ref[k])
    return s,g,xy,rows,ep,m

def simulate(name):
    s,g,xy,rows,ep,m=get()
    opt=json.loads((rb.OUT/'policy.json').read_text())
    assert opt['door']==[12,3,10]
    if name=='center':opt['door'][-1]=0
    elif name!='original':raise ValueError(name)
    acts=rb.goal_policy(xy,opt)
    assert np.all(abs(acts)<=1) and acts.dtype==np.float32
    out=np.array([path(p,q,a) for p,q,a in zip(s,g,acts)],dtype='i1')
    np.savez_compressed(here/(name+'.npz'),rows=rows,values=out)
    print(name,(out>0).sum(0))

def evaluate(out):
    s,g,xy,rows,ep,m=get()
    records=[]
    sampled=rb.load(rb.OUT,'confirmation')
    kept=m & np.isin(ep,sampled['episode'])
    def beyond(a,b):
        return ((a[:,0]<=100)&(b[:,0]>=124))|((a[:,0]>=124)&(b[:,0]<=100))
    far=beyond(sampled['start'],sampled['goal'])
    with (rb.OUT/'confirmation.csv').open(encoding='utf-8-sig') as f:
        trials=list(csv.DictReader(f))
    assert np.array_equal(sampled['idx'],[int(r['row']) for r in trials])
    for k,n in [('goal',298),('blind',185),('no_pulse',173)]:
        hits=np.array([int(r[k+'_first']) for r in trials])>0
        assert far.sum()==300 and hits[far].sum()==n
    assert sum(int(r['goal_first'])>0 and int(r['outside'])==1 for r in trials)==1833

    for name in ['original','center']:
        data=np.load(here/(name+'.npz'))
        assert np.array_equal(data['rows'],rows)
        values=data['values']
        assert values.shape==(len(rows),6) and np.all((values>=0)&(values<=50))
        for subset,mask in [('moderate',m),('strict',np.ones(len(m),bool)),('extra',~m),('earlier_confirmation_moderate',kept),('earlier_confirmation_strict',np.isin(ep,sampled['episode']))]:
            ids,inv,n=np.unique(ep[mask],return_counts=True,return_inverse=True)
            for j,rule in enumerate(fields):
                ok=values[mask,j]>0
                per=np.bincount(inv,weights=ok)/n
                records.append(dict(policy=name,subset=subset,rule=rule,windows=len(ok),episodes=len(n),hits=int(ok.sum()),balanced=float(per.mean())))
        if name=='original':
            initial=values>0
        with (out/'clear.csv').open(encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    if r['policy']!=('goal' if name=='original' else 'center'):continue
                    i=np.searchsorted(rows,int(r['row']))
                    j=3 if r['manifest'].startswith('strict') else 0
                    assert values[i,j]==int(r['first'])
                    assert values[i,5 if j else 4]==int(r['terminal'])
        if name!='original':
            final=values>0
            print('gained / lost',(~initial & final).sum(0),(initial & ~final).sum(0))
    for rec in records:
        if rec['subset']!='extra':print(list(rec.values()))
    save(out,'clear_census.csv',records)
if __name__=='__main__':
    if sys.argv[1] in ['original','center']:simulate(sys.argv[1])
    else:evaluate(Path(sys.argv[1]))
