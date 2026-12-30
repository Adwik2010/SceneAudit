"""Paired whole-layout inference for matched fixed/varied training and map conflicts."""
from pathlib import Path
import sys,csv
import numpy as np
import rooms

src=Path(__file__).resolve().parent
door=src/'controls'/'doors'
models=['frozen','fixed','varied']

def hit(d,sel):
    return np.take_along_axis(d['closest'],sel[...,None],axis=-1)[...,0]<1

def score(d,mode,costs,cohort):
    ok=hit(d,costs.argmin(-1))
    assert np.isfinite(costs).all()
    cells=[]
    for shift in sorted(set(d['shift'])):
        for gate in (49+shift,101+shift):
            part=ok[(d['shift']==shift)&(d['door']==gate)]
            assert part.size==256
            cells.append(str(int(part.sum())))
    print(cohort,mode,cells,int(ok.sum()),ok.size)
    return dict(cohort=cohort,model=mode,by_height='/'.join(cells),correct=int(ok.sum()),
                trials=ok.size,margin=float(ok.mean()-.5)),ok

def bootstrap(delta,seed):
    counts=np.random.default_rng(seed).multinomial(64,np.full(64,1/64),40000)
    val=counts@delta.reshape(64,-1).mean(axis=1)/64
    return [float(x) for x in np.quantile(val,[.025,.975])]

def validate(d):
    assert np.array_equal(d['menu'][::2],d['menu'][1::2])
    for key in ('init','goal','base','shift'):
        assert np.array_equal(d[key][::2],d[key][1::2])
    assert (abs(d['door'][::2]-d['door'][1::2])==52).all()
    assert np.all(np.abs(d['menu'])<=1)
    assert np.array_equal(d['base'].reshape(64,-1)[:,0],np.arange(64))
    for metric in ('closest','terminal'):
        w=(d[metric]<1).reshape(64,-1,2,2,2,8)
        assert w.any(-1).all()
        for axis in (2,3,4):
            assert (w.sum(axis=axis).max(-1)==1).all()

def verify_paths(tr,d):
    train=np.concatenate([tr['starts'][:,0],tr['targets'][:,0]])
    test=np.concatenate([d['init'],d['goal']],1)[:,:,0]
    assert not np.intersect1d(train,test).size
    assert tr['moves'].shape==(512,25,2) and np.abs(tr['moves']).max()<=1
    for mode in ('fixed','varied'):
        for i,(s,m) in enumerate(zip(tr['starts'],tr['moves'])):
            gate=49 if mode=='fixed' else tr['openings'][i]
            expected=np.vstack([s,rooms.trajectory(rooms.Room(0,(0.,0.),gate),s,m)[4::5]])
            np.testing.assert_array_equal(expected,tr[mode+'_path'][i])
    assert not np.intersect1d(tr['openings'],[75,127]).size

def save(target,filename,rows):
    target.mkdir(exist_ok=True,parents=True)
    with (target/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run(out,source):
    d=dict(np.load(door/'rooms_doors.npz'))
    tree=np.load(src/'learned/predictions.npz')
    for metric in ('closest','terminal'):
        dist=np.take_along_axis(d[metric][None,None,None],tree['selected'][...,None],axis=-1)[...,0]
        np.testing.assert_array_equal(dist,tree[metric])
        keep=d['door']!=49
        good=dist<1
        assert good[:,1,0].sum()==4860 and good[:,1,1].sum()==252
        assert good[:,0,0,keep].sum()==645 and good[:,1,0,keep].sum()==3580
        print('structured',metric,good.mean((0,3,4,5)))
    d['frozen']=np.load(door/'history1.npz')['lewm'][:,:2]
    d.update(dict(np.load(source/'adaptation.npz')))
    tr=dict(np.load(source/'training.npz'))
    verify_paths(tr,d)
    for mode in models[1:]:
        trace=d[mode+'_loss']
        assert trace.shape==(8,40) and np.isfinite(trace).all()
        print(mode,trace.mean(1))
    scores=[]
    effects=[]
    datasets=[('matched',d,6441)]
    if (source/'midpoint.npz').exists():
        mid=dict(np.load(source/'midpoint.npz'))
        assert np.all(mid['shift']==26)
        assert not np.intersect1d(tr['openings'],mid['door']).size
        assert hit(mid,mid['analytic']).all()
        assert set(mid['door'])=={75,127}
        datasets.append(('midpoint',mid,615))
        for j,(s,g,m,opening) in enumerate(zip(mid['init'],mid['goal'],mid['menu'],mid['door'])):
            r=rooms.Room(0,(0.,0.),opening)
            path=np.stack([[rooms.trajectory(r,x,a) for a in m] for x in s])
            error=np.linalg.norm(path[:,None]-g[None,:,None,None],axis=-1)/16
            np.testing.assert_allclose(error.min(-1),mid['closest'][j],atol=1e-7)
    for title,data,seed in datasets:
        validate(data)
        success={}
        for model in models:
            row,success[model]=score(data,model,data[model],title)
            scores.append(row)
        delta=success['varied'].astype(float)-success['fixed']
        lo,hi=bootstrap(delta,seed)
        effects.append(dict(cohort=title,difference=float(delta.mean()),lo=lo,hi=hi,
                            gains=int((delta>0).sum()),losses=int((delta<0).sum())))
        print(effects[-1])
    save(out,'training.csv',scores)
    save(out,'effects.csv',effects)
    if (source/'channels.npz').exists():
        result=[]
        unrelated={}
        for mode,costs in np.load(source/'channels.npz').items():
            sel=costs.argmin(-1)
            assert np.array_equal(sel[0],d[mode].argmin(-1))
            assert np.array_equal(sel[3],sel[0][np.arange(256)^1])
            ok=hit(d,sel[0])
            unrelated[mode]=.5*(ok.astype(float)+hit(d,sel[3]))
            for key,p in zip(['aligned','initial','goal','both'],sel):
                current=hit(d,p)
                result.append(dict(model=mode,swapped=key,correct=int(current.sum()),
                                   changed=int((sel[0]!=p).sum()),lost=int((ok&~current).sum()),
                                   gained=int((~ok&current).sum())))
                print(result[-1])
        save(out,'channels.csv',result)
        observed=hit(d,d['varied'].argmin(-1)).astype(float)-hit(d,d['fixed'].argmin(-1))
        independent=unrelated['varied']-unrelated['fixed']
        terms=[]
        for term,part in [('original',observed),('independent_wall',independent),
                          ('alignment_difference',observed-independent)]:
            lo,hi=bootstrap(part,6441)
            terms.append(dict(term=term,total=float(part.sum()),rate=float(part.mean()),lo=lo,hi=hi))
            print(terms[-1])
        save(out,'map_terms.csv',terms)
    assert len(datasets)==2 and (source/'channels.npz').exists(), 'Incomplete, add midpoint.py and channels.py outputs'

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else src/'adapted')
