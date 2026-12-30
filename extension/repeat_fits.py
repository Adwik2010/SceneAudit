"""Repeat the adaptation protocol for two additional prespecified data and fit seeds."""
from pathlib import Path
import time,sys
import numpy as np
import torch
import infer,adapt

if __name__=='__main__':
    weights,cache,out=map(Path,sys.argv[1:4])
    cache.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    adapt.begin=time.monotonic()
    torch.set_num_threads(7)
    torch.set_num_interop_threads(1)
    mid=np.load(Path(infer.__file__).resolve().parent/'adapted/midpoint.npz')
    for run in [1,2]:
        path=cache/f'training{run}.npz'
        if not path.exists():
            adapt.generate(infer.network(weights,'rooms'),path,748113+run)
        raw=np.load(path)
        record={k:raw[k] for k in ['starts','targets','openings','moves','fixed_path','varied_path']}
        for mode in ('fixed','varied'):
            net=infer.network(weights,'rooms')
            record[mode+'_loss']=adapt.fit(net,raw,mode,6441+run)
            record[mode]=adapt.score(net)
            record[mode+'_mid']=adapt.score(net,mid)
            print('evaluated',run,mode,round(time.monotonic()-adapt.begin,1),flush=True)
            np.savez_compressed(out/f'repeat{run}.npz',**record)
