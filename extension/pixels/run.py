"""Fit with 'python -B run.py fit'. Replay with 'python -B run.py' (NumPy)."""
from frames import HERE, SRC, SEEDS, ARMS, HELD, dot, strip, np, rooms, sys
import json

KINDS=('absolute','local')

def project(p,a,masks,gain,kind):
    side=np.where(p[:,0]<112,-1,1)
    guess=p+gain*a
    x=side*(guess[:,0]-112)
    y=guess[:,1]
    if kind=='local':
        i=np.floor(y).astype(int)
        ix=i[:,None]+np.arange(-3,4)
        rows=np.arange(len(y))[:,None]
        mass=masks[rows,ix.clip(0,223)].sum(1)
        nxt=masks[rows,(ix+1).clip(0,223)].sum(1)
        features=np.column_stack([x,mass+(y-i)*(nxt-mass)])
    else:
        center=(masks*np.arange(224)).sum(1)/masks.sum(1)
        features=np.column_stack([x,y,center])
    return side,guess,features.astype(np.float32)

def fit():
    import sklearn
    from sklearn.tree import DecisionTreeClassifier
    models=[]
    for seed in SEEDS:
        for arm in ARMS:
            with np.load(HERE/f'{seed}_{arm}.npz') as train:
                p,q,a,masks=[train[k] for k in ('p','q','a','masks')]
            if arm=='fixed':
                paired=np.c_[p,a]
            else:
                np.testing.assert_array_equal(paired,np.c_[p,a])
            gain=round(float(np.median((q[:,1]-p[:,1])/a[:,1])))
            for kind in KINDS:
                _,z,X=project(p,a,masks,gain,kind)
                dev=np.abs(z[:,0]-q[:,0])>.25
                contact=float(np.median(np.abs(q[dev,0]-112)))
                clf=DecisionTreeClassifier(max_depth=16,min_samples_leaf=2,random_state=seed)
                t=clf.fit(X,dev).tree_
                nodes=np.column_stack([t.children_left,t.children_right,t.feature,
                                       t.threshold,t.value[:,0].argmax(1)])
                models.append(dict(seed=seed,arm=arm,kind=kind,gain=gain,
                                   deviations=int(dev.sum()),contact=contact,nodes=nodes.tolist()))
    data=dict(numpy=np.__version__,sklearn=sklearn.__version__,models=models)
    (HERE/'trees.json').write_text(json.dumps(data)+'\n',encoding='utf8')

def predict(model,p,masks,actions):
    nodes=np.array(model['nodes'])
    left,right,feat,_,label=nodes.astype(int).T
    for a in actions.transpose(1,0,2):
        side,p,X=project(p,a,masks,model['gain'],model['kind'])
        node=np.zeros(len(p),int)
        while (left[node]>=0).any():
            idx=np.flatnonzero(left[node]>=0)
            cur=node[idx]
            node[idx]=np.where(X[idx,feat[cur]]<=nodes[cur,3],left[cur],right[cur])
        hit=label[node].astype(bool)
        p[hit,0]=112+side[hit]*model['contact']
    return p

def read_images(packet):
    images=np.array([[rooms.render(rooms.Room(0,(0.,0.),float(g)),p)
                     for p in group] for g,group in zip(packet['door'],
                     np.concatenate([packet['init'],packet['goal']],axis=1))])
    dots=np.array([[dot(im) for im in group] for group in images])
    masks=np.array([[strip(im) for im in group[:2]] for group in images])
    return dots,masks

def choose(model,dots,masks,menu):
    n,k,t,_=menu.shape
    starts=np.repeat(dots[:,:2].reshape(-1,2),k,axis=0)
    strips=np.repeat(masks.reshape(-1,224),k,axis=0)
    actions=np.repeat(menu,2,axis=0).reshape(-1,t,2)
    end=predict(model,starts,strips,actions)
    error=end.reshape(n,2,1,k,2)-dots[:,None,2:,None,:]
    return np.linalg.norm(error,axis=-1).argmin(-1)

def score(save):
    models=json.loads((HERE/'trees.json').read_text(encoding='utf8'))['models']
    d=dict(np.load(SRC/'ordering/tight.npz'))
    assert np.isin(d['door'],HELD).all()
    assert np.all(d['door'][::2]!=d['door'][1::2])
    for name in ('init','goal','menu'):
        np.testing.assert_array_equal(d[name][::2],d[name][1::2])
    dots,masks=read_images(d)
    choices=np.array([[choose(m,dots,w,d['menu']) for w in
                      (masks,masks[np.arange(len(masks))^1])] for m in models],np.uint8)
    report=[]
    for m,pair in zip(models,choices):
        row={k:v for k,v in m.items() if k!='nodes'}
        for metric in ('closest','terminal'):
            w=np.take_along_axis(d[metric][None],pair[...,None],axis=-1)[...,0]<1
            row[metric]=w.sum((1,2,3)).tolist()
        print(row)
        report.append(row)
    if save:
        (HERE/'counts.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
        np.savez_compressed(HERE/'choices.npz',choices=choices)
    else:
        assert report==json.loads((HERE/'counts.json').read_text(encoding='utf8'))
        np.testing.assert_array_equal(choices,np.load(HERE/'choices.npz')['choices'])

if __name__=='__main__':
    save=sys.argv[1:]==['fit']
    if save:
        fit()
    score(save)
