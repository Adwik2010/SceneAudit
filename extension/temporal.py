"""Exact command visibility profile. Full balanced-permutation fixture, CPU NumPy."""
import itertools,sys
from pathlib import Path
import numpy as np
from math import comb
import rooms
from training_check import save

dots=[57,93]
cells=list(itertools.product((49,101),dots,dots))
types=[(-1,1),(0,1),(-1,0)]
width=comb(16,8)

def make():
    bits=np.zeros((width,16),dtype=np.int8)
    for j,idx in enumerate(itertools.combinations(range(16),8)):
        bits[j,list(idx)]=1
    m=np.zeros((3,width,25,2),np.float32)
    m[:,:,:,0]=(99.5-60)/50
    m[:,:,10:15,0]=1
    for j,(low,high) in enumerate(types):
        act=.9*np.where(bits==1,high,low)
        m[j,:,2:10,1]=act[:,:8]
        m[j,:,15:23,1]=act[:,8:]
    return bits,m.reshape(-1,25,2)

def simulate(m):
    path=np.empty((len(m),25,2),np.float32)
    for door,sy in itertools.product((49,101),dots):
        x=np.full(len(m),60,np.float32)
        y=np.full(len(m),sy,np.float32)
        for t,(dx,dy) in enumerate(m.transpose(1,2,0)*5):
            left=x<112
            x=np.clip(x+dx,21,203)
            y=np.clip(y+dy,21,203)
            blocked=abs(y-door)>15.75
            x[blocked&left&(x>100)]=99.5
            x[blocked&~left&(x<124)]=124.5
            path[:,t,0]=x
            path[:,t,1]=y
        spec=rooms.Room(0,(0.,0.),float(door))
        for ix in np.arange(0,len(m),113):
            ref=rooms.trajectory(spec,(60,sy),m[ix])
            np.testing.assert_array_equal(path[ix],ref)
        for gy in dots:
            ok=np.square(path[:,:,0]-170)+np.square(path[:,:,1]-gy)<256
            assert np.array_equal(ok.any(1),ok[:,-1])
            yield ok[:,-1]

def exact_curve(bits,win):
    # Every subset with a first-half and b second-half positions is related by
    # within-half permutations. The entire bank and payoff labels are invariant.
    result=[]
    for k in range(9):
        vals=[]
        for a in range(k+1):
            b=k-a
            code=bits[:,0:a].sum(1)*(b+1)+bits[:,8:8+b].sum(1)
            # For fixed a,b all patterns with the same two observed counts are
            # isomorphic. Pooling their equal conditional means is exact.
            ids=code[None,:]+np.arange(3)[:,None]*(a+1)*(b+1)
            counts=np.bincount(ids.ravel())
            tab=np.stack([np.bincount(ids.ravel(),weights=row) for row in win])
            vals.append((tab[:,counts>0]/counts[counts>0]).max(1))
        best=np.max(vals,axis=0)
        result.append(dict(k=k,scene_specific=float(best.mean()),
                           common=float(np.max(np.mean(vals,axis=1))),
                           near=float(best[0]),far=float(best[3]),opposite=float(best[1])))
        np.testing.assert_allclose(best[[0,7]],best[0])
        np.testing.assert_allclose(best[[3,4]],best[3])
        np.testing.assert_allclose(best[[1,2,5,6]],best[1])
        np.testing.assert_allclose(best[3],1/comb(16-k,8))
        print(result[-1])
    return result

def run(out):
    bits,m=make()
    w=np.stack(list(simulate(m)))
    assert w.shape==(8,38610)
    print('hits',w.sum(1))
    tensor=w.reshape(2,2,2,-1)
    for j in range(3):
        assert tensor.sum(j).max()==1
    # Predicted free vertical position at entry and terminal location suffice.
    mid=m[:,:10,1].sum(1)*5
    end=m[:,:,1].sum(1)*5
    for (door,s,g),hits in zip(cells,w):
        approx=(abs(s+mid-door)<=15.75)&(abs(s+end-g)<16)
        np.testing.assert_array_equal(approx,hits)
    # Verify the full outcome, not just column maxima, is invariant within halves.
    for v in w.reshape(8,3,width):
        for group in v:
            for n in range(9):
                assert np.unique(group[bits[:,:8].sum(1)==n]).size==1
    table=exact_curve(bits,w)
    assert table[-1]['scene_specific']==1 and table[-2]['scene_specific']<1
    save(out,'temporal.csv',table)
if __name__=='__main__':run(Path(sys.argv[1]))
