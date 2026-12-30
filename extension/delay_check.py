"""Offline scorer for all confirmed windows. No HDF5, neural weights or image archive."""
from pathlib import Path
import sys,csv,json
import numpy as np
import room_blind as rb
from delay.policy import plan
from training_check import save

def evaluate(output):
    root=Path(__file__).resolve().parent
    folder=root/'delay'
    for line in (folder/'freeze.sha256').read_text().splitlines():
        h,name=line.split()
        assert rb.digest(folder/name)==h
    obs=np.load(folder/'feedback.npz')
    goal=np.load(root/'weighting/decoded.npz')
    data=np.load(folder/'labels.npz')
    rows,s,g,ep=[data[k] for k in ('rows','start','goal','episode')]
    assert len(np.unique(rows))==len(rows)==134345
    assert len(np.unique(ep))==1990
    assert np.array_equal(rows,obs['rows']) and np.array_equal(rows,goal['rows'][:-1])
    assert goal['rows'][-1]==920783
    wait=rb.simulate(s,g,np.zeros((25,2),'f'),paths=True)
    z=wait[:,-1]
    assert np.all(wait==z[:,None])
    assert np.all(z==s,axis=1).sum()==134050
    c=obs['xy']
    f=goal['xy'][:-1]
    for i in range(0,len(rows),137):
        assert np.array_equal(c[i],rb.locate(rb.rooms.render(rb.rooms.Room(0,(0.,0.)),z[i])))
    before=np.linalg.norm(z-g,axis=1)<16
    args=json.loads((root/'controls/room_blind/policy.json').read_text())
    cases={'fixed':rb.act_blind(args),'goal':rb.goal_policy(f,args),'delay':plan(c,f)}
    results=[]
    for name,a in cases.items():
        start=z if name=='delay' else s
        p=rb.simulate(start,g,a,paths=True)
        hits=np.linalg.norm(p-g[:,None],axis=-1)<16
        ok=hits.any(1)
        if name=='delay':
            ok|=before
            assert rows[~ok].tolist()==[889848,889849]
            assert (ep[~ok]==9667).all()
            assert ok[~before].sum()==122053
            assert hits[:,-1].sum()==134343
        assert int(ok.sum())==dict(fixed=105563,goal=132826,delay=134343)[name]
        row=dict(policy=name,windows=len(s),hits=int(ok.sum()),terminal=int(hits[:,-1].sum()),
                 on_wait_misses=int(ok[~before].sum()),wait_misses=int((~before).sum()))
        print(row)
        results.append(row)
    save(output,'delay.csv',results)
if __name__=='__main__':evaluate(Path(sys.argv[1]))
