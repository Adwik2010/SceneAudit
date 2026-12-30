"""Generate and score new action sequences. No menu or wall coordinate in the proposal."""
from run import HERE, np, rooms, read_images, predict
import json,sys
from pathlib import Path
from training_check import save
import tight

def propose(s,g):
    aims=np.arange(26,199)
    moves=np.empty((len(s),len(aims),25,2),np.float32)
    moves[:,:,:,0]=np.sign(g[:,0]-s[:,0])[:,None,None]
    y=s[:,1,None]
    for i in range(25):
        target=aims[None,:] if i<11 else g[:,1,None]
        delta=np.clip(target-y,-5,5)
        moves[:,:,i,1]=delta/5
        y=y+delta
    return moves

def search(model,s,g,wall,proposals):
    if len(s)>32:
        return np.concatenate([search(model,s[j:j+32],g[j:j+32],wall[j:j+32],proposals[j:j+32])
                               for j in range(0,len(s),32)])
    k=proposals.shape[1]
    end=predict(model,np.repeat(s,k,axis=0),np.repeat(wall,k,axis=0),proposals.reshape(-1,25,2))
    cost=np.square(end.reshape(-1,k,2)-g[:,None]).sum(-1)
    return cost.argmin(1)

def main(out):
    models=json.loads((HERE/'trees.json').read_text(encoding='utf8'))['models']
    d=tight.design(seed=413936,layouts=64)
    # The caller erases all supplied plans and outcomes before inference.
    visible={k:d[k] for k in ('init','goal','door')}
    dots,masks=read_images(visible)
    i,j,h=np.indices((len(dots),2,2)).reshape(3,-1)
    s,g=dots[i,j],dots[i,h+2]
    proposals=propose(s,g)
    assert np.abs(proposals).max()<=1
    scores=[]
    cache={}
    for m in models:
        for swap in [0,1]:
            wall=masks[i^swap,j]
            key=(m['kind'],m['gain'],m['contact'],str(m['nodes']),swap)
            if key not in cache:cache[key]=search(m,s,g,wall,proposals)
            scores.append(cache[key])
    outcomes={}
    results=[]
    for m,both in zip(models,np.stack(scores).reshape(len(models),2,len(i))):
        rec={k:m[k] for k in ('arm','kind','seed')}
        for name,sel in zip(['aligned','swapped'],both):
            for r,w in enumerate(sel):
                if (r,w) in outcomes:continue
                physical=rooms.Room(0,(0.,0.),float(d['door'][i[r]]))
                traj=rooms.trajectory(physical,d['init'][i[r],j[r]],proposals[r,w])
                good=np.linalg.norm(traj-d['goal'][i[r],h[r]],axis=-1)<16
                outcomes[r,w]=(int(good.any()),int(good[-1]))
            a,t=np.sum([outcomes[r,w] for r,w in enumerate(sel)],0)
            rec[name]=int(a)
            rec[name+'_terminal']=int(t)
        print(rec)
        results.append(rec)
    save(out,'search.csv',results)

if __name__=='__main__':main(Path(sys.argv[1]))
