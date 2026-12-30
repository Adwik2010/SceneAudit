"""History-one predictor rerun with both wall inputs crossed, other features fixed."""
from pathlib import Path
import sys
import torch
import numpy as np
import infer
from adapt import actions,base,bank

@torch.inference_mode()
def run(weights,cache,out):
    z=torch.from_numpy(np.load(base/'encoded.npz')['lewm_probe'])
    menus=actions(bank['menu']).reshape(-1,8,5,10)
    alt=np.arange(len(z))^1
    for key in ('menu','init','goal','shift','base'):
        assert np.array_equal(bank[key],bank[key][alt])
    assert (bank['door']!=bank['door'][alt]).all()
    result={}
    for mode in ('frozen','fixed','varied'):
        net=infer.network(weights,'rooms')
        if mode!='frozen':
            net.load_state_dict(torch.load(cache/(mode+'.pt'),map_location='cpu',weights_only=True))
        rows=[]
        for i,menu in enumerate(menus):
            p=infer.project(net,z[i,:2],menu,history=1)
            rows.append(torch.stack([(p[:,None]-z[k,None,2:,None,:]).square().sum(-1)
                                     for k in (i,alt[i])]))
        aligned,other_goal=np.stack(rows).transpose(1,0,2,3,4)
        result[mode]=np.stack([aligned,other_goal[alt],other_goal,aligned[alt]])
        print(mode,flush=True)
    np.savez_compressed(out/'channels.npz',**result)
if __name__=='__main__':
    torch.set_num_threads(7)
    torch.set_num_interop_threads(1)
    run(*map(Path,sys.argv[1:4]))
