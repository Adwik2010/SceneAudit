"""Produce RGB pairs and extract training observations. No state leaves pairs()."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'

import hashlib
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
if not (SRC/'rooms.py').is_file():
    SRC = HERE.parents[1]/'check8/work/extension'
sys.path.insert(0,str(SRC))
import rooms

SEEDS = (9121,9122,9123)
ARMS = ('fixed','varied')
N = 4096
HELD = (77,78,79,145,146,147)

def pairs(seed,arm):
    rng=np.random.default_rng(seed)
    x=rng.integers(96,101,N)
    sign=rng.choice([-1,1],N)
    z=np.column_stack([112+sign*(x-112),rng.integers(30,195,N)])
    a=np.column_stack([sign*rng.integers(1,6,N),
                       rng.choice([-1,1],N)*(rng.integers(0,5,N)+.75)]).astype(np.float32)/5
    doors=rng.choice(np.setdiff1d(np.arange(35,178),HELD),N)
    if arm=='fixed':
        doors.fill(49)
    assert not np.isin(doors,HELD).any()
    # Group by background to reuse the renderer's geometry cache.
    for i in np.argsort(doors,kind='stable'):
        r=rooms.Room(seed,(0.,0.),float(doors[i]))
        new=rooms.trajectory(r,z[i],[a[i]])[0]
        yield i, rooms.render(r,z[i]), a[i], rooms.render(r,new)

def dot(im):
    red=im[...,0].astype(np.int16)-im[...,1]
    y,x=np.where(red>=red.max()-1)
    return x.mean(), y.mean()

def strip(im):
    wall=im[:,112,0]>200
    wall[:20]=False
    wall[204:]=False
    return wall

def collect(job):
    seed,arm=job
    p,q,a=np.empty((3,N,2))
    masks=np.empty((N,224),bool)
    for i,im,cmd,nxt in pairs(seed,arm):
        p[i],q[i],a[i],masks[i]=dot(im),dot(nxt),cmd,strip(im)
    np.savez_compressed(HERE/f'{seed}_{arm}.npz',p=p,q=q,a=a,masks=masks)
    return (seed,arm,hashlib.sha256(p.tobytes()+a.tobytes()).hexdigest())

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(collect,[(s,arm) for arm in ARMS for s in SEEDS]):
            print(result,flush=True)
