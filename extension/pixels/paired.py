"""Proposal support and ranking with the same layouts, horizon and scene inputs."""
from search import HERE, read_images, tight, np, propose, search, Path, json, sys
from run import choose
from training_check import save

def success_grid(s,g,doors,a):
    p=np.repeat(s[:,None,:],a.shape[1],axis=1).astype('f')
    hit=np.zeros(a.shape[:2],bool)
    for step in range(25):
        left=p[:,:,0]<112
        p=(p+a[:,:,step]*5).clip(21,203)
        x,y=p.transpose(2,0,1)
        wall=abs(y-doors[:,None])>15.75
        x[left&wall&(x>100)]=99.5
        x[~left&wall&(x<124)]=124.5
        hit|=((p-g[:,None])**2).sum(-1)<256
    return hit

def main(out):
    d=tight.design(seed=413936,layouts=64)
    dots,masks=read_images(d)
    i,j,h=np.indices((len(dots),2,2)).reshape(3,-1)
    s,g=dots[i,j],dots[i,h+2]
    generated=propose(s,g)
    w=success_grid(s,g,d['door'][i],generated)
    given=success_grid(s,g,d['door'][i],d['menu'][i])
    assert np.array_equal(given,d['closest'][i,j,h]<1)
    models=json.loads((HERE/'trees.json').read_text(encoding='utf8'))['models']
    rows=[]
    cache={}
    for m in models:
        for swap in (0,1):
            mask=masks[np.arange(len(dots))^swap]
            key=(m['kind'],m['gain'],m['contact'],str(m['nodes']),swap)
            if key not in cache:
                cache[key]=(choose(m,dots,mask,d['menu']).ravel(),
                            search(m,s,g,mask[i,j],generated))
            for name,a,selection in zip(['provided','generated'],[given,w],cache[key]):
                oracle=a.any(1)
                ok=a[np.arange(len(i)),selection]
                rows.append(dict(seed=m['seed'],training=m['arm'],features=m['kind'],
                              wall=['aligned','swapped'][swap],bank=name,plans=a.shape[1],
                              trials=len(i),winning_actions=int(a.sum()),oracle=int(oracle.sum()),
                              selected=int(ok.sum()),proposal_misses=int((~oracle).sum()),
                              ranking_misses=int((oracle&~ok).sum())))
    print('label checks',[(r['features'],r['bank'],r['oracle'],r['selected'])
          for r in rows if r['wall']=='aligned' and r['seed']==9121])
    save(out,'paired.csv',rows)
if __name__=='__main__':main(Path(sys.argv[1]))
