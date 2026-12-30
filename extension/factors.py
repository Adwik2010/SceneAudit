"""Extend the same-menu audit to any full crossing of discrete factors."""
from dataclasses import dataclass
import numpy as np
from choice_audit import audit

@dataclass(frozen=True)
class FactorAudit:
    matched:float
    individual:float
    strongest:float
    margin:float
    factors:dict

def cross(utility, choices, names):
    """All combinations equally weighted, same plan order at every combination.

    Last utility axis is the plan. Other axes are the factors within ONE
    background layout. choices has the factor shape and integer plan IDs.
    The strongest alternative may neglect a different factor per layout,
    chosen once for the whole layout in hindsight. It may not switch which
    input is missing after seeing the value of that input.
    """
    r=np.asarray(utility,dtype=float)
    a=np.asarray(choices)
    if r.ndim<2 or min(r.shape[:-1])<2 or r.shape[:-1]!=a.shape:
        raise ValueError("one choice at every cell and at least two levels per factor")
    if len(names)!=a.ndim or len(set(names))!=len(names):
        raise ValueError("give each factor a distinct name")
    stats={}
    for i,key in enumerate(names):
        x=np.moveaxis(r,i,-2).reshape(-1,r.shape[i],r.shape[-1])
        z=np.moveaxis(a,i,-1).reshape(-1,r.shape[i])
        blocks=[audit(m,b).metrics() for m,b in zip(x,z)]
        stats[key]={k:float(np.mean([q[k] for q in blocks])) for k in blocks[0]}
    M=stats[names[0]]['M']
    C=stats[names[0]]['C']
    B=max(q['B'] for q in stats.values())
    return FactorAudit(M,C,B,M-B,stats)
