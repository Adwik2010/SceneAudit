"""CPU inference on one identical candidate set per layout. Preserves all 25 costs."""
import os
os.environ["HF_HUB_OFFLINE"]="1"
import io, types, argparse, time
from pathlib import Path
import numpy as np
import torch
from transformers import ViTConfig, ViTModel
from checkpoints import checked
import push

def upstream(base,name):
    # The two reviewed source files have immutable, hard-coded SHA256 pins.
    mod=types.ModuleType(name)
    exec(compile(checked(base/(name+'.py')),name+'.py','exec'),mod.__dict__)
    return mod

def network(base, tag):
    m=upstream(base,'module')
    j=upstream(base,'jepa')
    cfg=ViTConfig(image_size=224,patch_size=14,hidden_size=192,intermediate_size=768,
                  num_hidden_layers=12,num_attention_heads=3)
    vit=ViTModel(cfg,add_pooling_layer=False,use_mask_token=False)
    pred=m.ARPredictor(num_frames=3,input_dim=192,hidden_dim=192,output_dim=192,
                      depth=6,heads=16,mlp_dim=2048,dim_head=64,dropout=.1)
    def projector(): return m.MLP(192,2048,192,norm_fn=torch.nn.BatchNorm1d)
    net=j.JEPA(vit,pred,m.Embedder(input_dim=10,emb_dim=192),projector(),projector())
    state=torch.load(io.BytesIO(checked(base/(tag+'.pt'))),map_location='cpu',weights_only=True)
    net.load_state_dict(state,strict=True)
    return net.eval().requires_grad_(False)

def transform(im):
    x=torch.from_numpy(im).float()/255.
    return ((x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])).permute(0,3,1,2).contiguous()

def project(net, z, actions, history=3):
    n,k=len(z),len(actions)
    h=z.repeat_interleave(k,dim=0)[:,None,:]
    act=net.action_encoder(actions).repeat(n,1,1)
    for t in range(5):
        new=net.predict(h[:,-history:],act[:,max(t-history+1,0):t+1])[:,-1:]
        h=torch.cat([h,new],dim=1)
    return h[:,-1].reshape(n,k,-1)

@torch.inference_mode()
def predict(net, images, menu, mean, sd, starts=4, check=False, history=3):
    x=transform(np.concatenate([images,np.full_like(images[:1],128)]))
    acts=torch.tensor((menu-mean)/sd,dtype=torch.float32).reshape(len(menu),5,10)
    z=net.encode({'pixels':x[:,None]})['emb'][:,0]
    p=project(net,torch.cat([z[:starts],z[-1:]],dim=0),acts,history)
    cost=(p[:,None]-z[None,starts:-1,None,:]).square().sum(-1)
    assert torch.isfinite(cost).all()
    diff=0.
    if check:
        k=len(menu)
        info={key:x[idx:idx+1].reshape(1,1,1,3,224,224).expand(1,k,1,3,224,224)
              for key,idx in [('pixels',0),('goal',starts)]}
        info['action']=acts[None,:,:1]
        ref=net.get_cost(info,acts[None])[0]
        diff=float((ref-cost[0,0]).abs().max())
        torch.testing.assert_close(cost[0,0],ref,atol=.003,rtol=3e-5)
        assert ref.argmin()==cost[0,0].argmin()
    return cost.numpy(),diff

@torch.inference_mode()
def score(opt,task,nets):
    start=time.time()
    packet=np.load(opt.banks/(task+'.npz'))
    images=packet['rgb']
    menus=packet['menu']
    if task.startswith('rooms'):
        stats=np.load(opt.rooms)
        mean,std=stats['mean'],stats['std']
    else: mean,std=push.ACTION_MEAN,push.ACTION_STD
    contents={k:packet[k] for k in packet.files if k not in ('path','rgb')}
    contents.update(mean=mean,std=std)
    if 'path' in packet.files and not task.startswith('rooms'):
        from visibility import visible
        contents['visible']=visible(packet['path']).all(axis=-1)
        contents['initial_visible']=visible(packet['init'])
        contents['goal_visible']=visible(packet['goal'])
    n=int(contents.get('n_inputs',4))
    for tag,net in nets.items():
        costs=[]
        diffs=[]
        for index,(im,menu) in enumerate(zip(images,menus)):
            cost,diff=predict(net,im,menu,mean,std,n,check=(index==0))
            costs.append(cost)
            if index==0: diffs.append(diff)
            if index%12==0: print(task,tag,index,diff,round(time.time()-start,1),flush=True)
        contents[tag]=np.stack(costs)
        contents[tag+'_reference_error']=np.array(diffs)
    opt.out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(opt.out/(task+'.npz'),**contents)
    print('complete',task,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('weights',type=Path)
    ap.add_argument('banks',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('tasks',nargs='+')
    ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--rooms',type=Path)
    opt=ap.parse_args()
    torch.set_num_threads(opt.threads)
    torch.set_num_interop_threads(1)
    for family in ['push','rooms']:
        todo=[t for t in opt.tasks if t.startswith('rooms')==(family=='rooms')]
        if todo:
            nets={tag:network(opt.weights,family+s) for tag,s in [('lewm',''),('ngc','2')]}
            print('strict weights loaded',family,flush=True)
            for task in todo:score(opt,task,nets)
