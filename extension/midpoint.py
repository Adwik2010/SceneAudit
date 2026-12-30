"""Untuned interpolation of door heights with new menu draws. CPU rerun."""
from pathlib import Path
import sys
import torch
import numpy as np
import infer,doors
from adapt import actions

@torch.inference_mode()
def run(weights,cache,out):
    doors.generate(cache/'new',seed=200523,shifts=(26,))
    d=dict(np.load(cache/'new/rooms_doors.npz'))
    im=d.pop('rgb').reshape(-1,224,224,3)
    net=infer.network(weights,'rooms')
    z=torch.cat([net.encode({'pixels':infer.transform(im[i:i+24])[:,None]})['emb'][:,0]
                 for i in range(0,len(im),24)]).reshape(len(d['door']),4,192)
    d['features']=z.numpy()
    menus=actions(d['menu']).reshape(-1,8,5,10)
    for mode in ('frozen','fixed','varied'):
        if mode!='frozen':
            net.load_state_dict(torch.load(cache/(mode+'.pt'),map_location='cpu',weights_only=True))
        rows=[]
        for i,menu in enumerate(menus):
            p=infer.project(net,z[i,:2],menu,history=1)
            rows.append((p[:,None]-z[i,None,2:,None,:]).square().sum(-1))
        d[mode]=np.stack(rows)
        print('evaluated',mode,flush=True)
    np.savez_compressed(out/'midpoint.npz',**d)
if __name__=='__main__':
    torch.set_num_threads(7)
    torch.set_num_interop_threads(1)
    run(*map(Path,sys.argv[1:4]))
