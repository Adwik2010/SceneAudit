"""Factorial navigation experiment. All stages are physical velocity commands."""
from pathlib import Path
import sys
import numpy as np
import rooms
from rgb import rank
from room_blind import locate

def onebit(image, plans):
    y=locate(image)[1]
    return int(np.argmax(plans[:,:,1].sum(1)*(1 if y<112 else -1)))

def route(start,gap,target):
    sign=1 if start[0]<112 else -1
    x=99 if sign==1 else 125
    approach=np.array([x,gap])
    cross=approach+[sign*25,0]
    return np.vstack([np.tile((approach-start)/50,(10,1)),np.tile([sign,0],(5,1)),
                      np.tile((target-cross)/50,(10,1))]).astype(np.float32)

def opening(im):
    # Use red intensity to distinguish white gap from dark vertical wall.
    # Call on starts, whose dots lie far from the divider.
    return float(np.where(im[20:204,112,0]>200)[0].mean()+20)

def evaluate_one(a,b,m):
    ideal=route(locate(a),opening(a),locate(b))
    return ((ideal-m)**2).sum((1,2)).argmin()

def generate(out,seed=841201,shifts=(0,52)):
    out.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(seed)
    rows=[]
    for j in range(64):
        x=int(rng.integers(55,69)); xg=int(rng.integers(161,171))
        ys=49+rng.integers([5,44],[9,48])
        yg=49+rng.integers([5,44],[9,48])
        if j%2: x,xg=224-x,224-xg
        s=np.array([[x,y] for y in ys[rng.permutation(2)]],dtype=np.float32)
        g=np.array([[xg,y] for y in yg[rng.permutation(2)]],dtype=np.float32)
        gates=np.array([49,101])[rng.permutation(2)]
        plans=np.stack([route(a,gap,b) for a in s for gap in gates for b in g])
        plans=rng.permutation(plans)
        assert np.abs(plans).max()<=1
        for shift in shifts:
            for gap in gates:
                gate=int(gap+shift)
                spec=rooms.Room(j,(0.,0.),gate)
                start=s+[0.,shift]
                goal=g+[0.,shift]
                images=np.stack([rooms.render(spec,z) for z in [*start,*goal]])
                path=np.stack([[rooms.trajectory(spec,z,a) for a in plans] for z in start])
                d=np.linalg.norm(path[:,None]-goal[None,:,None,None],axis=-1)/16
                rgb,_x,_y=rank(images[:2],images[2:],plans,True)
                bit=np.stack([[onebit(z,plans)]*2 for z in images[:2]])
                analytic=np.stack([[evaluate_one(i,k,plans) for k in images[2:]] for i in images[:2]])
                rows.append(dict(base=j,shift=shift,door=gate,init=start,goal=goal,menu=plans,rgb=images,
                        terminal=d[...,-1],closest=d.min(-1),bit=bit,analytic=analytic,displacement=rgb))
    f={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    np.savez_compressed(out/'rooms_doors.npz',n_inputs=2,**f)
    win=(f['closest']<1).reshape(64,len(shifts),2,2,2,8)
    print('outcomes',win.shape,'winners per cell',np.unique(win.sum(-1),return_counts=True))
    print('cells per plan',np.unique(win.sum((2,3,4)),return_counts=True))
    for key in ['bit','analytic','displacement']:
        print(key,np.take_along_axis(f['closest'],f[key][...,None],3).reshape(-1).size,
              int((np.take_along_axis(f['closest'],f[key][...,None],3)<1).sum()))
if __name__=='__main__':generate(Path(sys.argv[1]))
