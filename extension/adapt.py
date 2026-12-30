"""Run matched adaptation. See ADAPT_PLAN.md for the design and scopes."""
import sys, time
from pathlib import Path
import numpy as np
import torch
import infer, doors, rooms

base=Path(infer.__file__).parent/'controls/doors'
bank=np.load(base/'rooms_doors.npz')
def examples(data_seed=748113):
    rng=np.random.default_rng(data_seed)
    data=[]
    for j in range(512):
        shift=52*((j>>1)&1)
        opening=49+shift+52*((j>>2)&1)
        aim=49+shift+52*((j>>3)&1)+rng.uniform(-2,2)
        def y():
            return 49+shift+rng.integers(2,13)+38*rng.integers(2)
        s=np.array([rng.integers(43,54),y()],dtype=np.float32)
        g=np.array([rng.integers(172,183),y()],dtype=np.float32)
        if j%2:
            s[0],g[0]=224-s[0],224-g[0]
        a=doors.route(s,aim,g).clip(-1,1)
        data.append((s,g,a,opening))
    return tuple(np.stack(c) for c in zip(*data))

def generate(net,output,data_seed=748113):
    starts,targets,moves,openings=examples(data_seed)
    test_x=set(np.concatenate([bank['init'],bank['goal']],axis=1)[:,:,0].ravel())
    assert not test_x.intersection(np.r_[starts[:,0],targets[:,0]])
    record=dict(starts=starts,targets=targets,moves=moves,openings=openings)
    for mode in ['fixed','varied']:
        result=[]
        paths=[]
        for j in range(0,512,4):
            frames=[]
            for k in range(j,j+4):
                spec=rooms.Room(0,(0.,0.),49. if mode=='fixed' else float(openings[k]))
                states=np.vstack([starts[k],rooms.trajectory(spec,starts[k],moves[k])[4::5]])
                paths.append(states)
                frames.extend(rooms.render(spec,z) for z in states)
            with torch.no_grad():
                x=infer.transform(np.stack(frames))
                z=net.encode({'pixels':x[:,None]})['emb'][:,0]
            result.append(z.numpy())
            if j%64==0:print(mode,j,round(time.monotonic()-begin,1))
        record[mode]=np.concatenate(result).reshape(512,6,192)
        record[mode+'_path']=np.stack(paths)
    np.savez_compressed(output,**record)

def actions(m):
    return torch.tensor((m-bank['mean'])/bank['std'],dtype=torch.float32)

def fit(net,data,mode,opt_seed=6441):
    for module in (net.action_encoder,net.predictor,net.pred_proj):
        module.requires_grad_(True)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=3e-5)
    z=torch.from_numpy(data[mode])
    x=z[:,:-1].reshape(-1,1,192)
    t=z[:,1:].reshape(-1,1,192)
    act=actions(data['moves']).reshape(-1,1,10)
    rng=torch.Generator().manual_seed(opt_seed)
    trace=[]
    for epoch in range(8):
        losses=[]
        for idx in torch.randperm(len(x),generator=rng).split(64):
            opt.zero_grad(set_to_none=True)
            pred=net.predict(x[idx],net.action_encoder(act[idx]))
            loss=(pred-t[idx]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        print(mode,epoch,np.mean(losses),round(time.monotonic()-begin,1))
        trace.append(losses)
    return np.array(trace)

@torch.inference_mode()
def score(net,other=None):
    z=torch.from_numpy(np.load(base/'encoded.npz')['lewm_probe'])
    if other is not None: z=torch.from_numpy(other['features'])
    out=[]
    menus=actions((bank if other is None else other)['menu']).reshape(-1,8,5,10)
    for i,menu in enumerate(menus):
        p=infer.project(net,z[i,:2],menu,history=1)
        out.append((p[:,None]-z[i,None,2:,None,:]).square().sum(-1).numpy())
    return np.stack(out)

if __name__=='__main__':
    weights,cache,out=map(Path,sys.argv[1:4])
    cache.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    begin=time.monotonic()
    torch.set_num_threads(7)
    torch.set_num_interop_threads(1)
    train=out/'training.npz'
    if not train.exists():
        generate(infer.network(weights,'rooms'),train)
    data=np.load(train)
    record={}
    for mode in ('fixed','varied'):
        net=infer.network(weights,'rooms')
        record[mode+'_loss']=fit(net,data,mode)
        torch.save(net.state_dict(),cache/(mode+'.pt'))
        record[mode]=score(net)
        np.savez_compressed(out/'adaptation.npz',**record)
        print('evaluated',mode,record[mode].shape,round(time.monotonic()-begin,1))
