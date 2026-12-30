"""Exploratory agent-color rule. No learned features or access to non-RGB state."""
import argparse
from pathlib import Path
import numpy as np

def point(frame,room):
    x=frame.astype(np.int16)
    mask=(x[...,0 if room else 2]-x[...,1])>65
    y,x=np.nonzero(mask)
    if not len(x): return np.array([112.,112.])*(1. if room else 512/224)
    return (np.array([x.mean(),y.mean()])+(0. if room else .5))*(1. if room else 512/224)

def rank(initial,goals,plans,room):
    init=np.stack([point(q,room) for q in initial])
    goal=np.stack([point(q,room) for q in goals])
    # Approximate pixels per control. No obstacles, velocities, contacts, or reward.
    displacement=plans.sum(1)*(5. if room else 40.)
    delta=goal[None,:,:]-init[:,None,:]
    distance=np.linalg.norm(delta[:,:,None,:]-displacement,axis=-1)
    return distance.argmin(2),init,goal

def build(bank,out):
    room=bank.stem.startswith("rooms")
    d=np.load(bank)
    n=int(d.get("n_inputs",4))
    rows=[rank(im[:n],im[n:],p,room) for im,p in zip(d["rgb"],d["menu"])]
    selected,start,goal=map(np.stack,zip(*rows))
    if "native" in bank.stem: selected=selected[:,0,0]
    assert selected.shape==d["kin"].shape
    out.mkdir(exist_ok=True,parents=True)
    extra={}
    if 'contact' in bank.name:
        import contact_baseline
        extra['tilt_rule']=contact_baseline.predict(d['rgb'],d['menu']).argmin(-1)
        if 'order' in bank.name:
            extra['later_rule']=contact_baseline.predict(d['rgb'],d['menu'][:,:,5:]).argmin(-1)
    np.savez_compressed(out/(bank.stem+".npz"),rgb_rule=selected,rgb_xy=start,rgb_target=goal,**extra)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("banks",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    for bank in sorted(args.banks.glob("*.npz")):
        if not any(t in bank.stem for t in ('tilt','_rgb','order_pilot')):build(bank,args.out)
