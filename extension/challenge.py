"""Run an RGB policy with its own commands or the eight common witnesses. CPU NumPy."""
import argparse,json
from pathlib import Path
import numpy as np
import rooms,tight
from room_blind import locate

FACTORS=('door','start','goal')

def _actions(value):
    a=np.asarray(value)
    if a.shape!=(25,2) or a.dtype.kind not in 'fiu':
        raise ValueError('return 25 pairs of numeric velocity controls')
    if not np.isfinite(a).all() or (a>1).any() or (a< -1).any():
        raise ValueError('commands must be finite and in [-1,1]')
    return a.astype(np.float32,copy=True)

def evaluate(policy,*,interface='free',layout_seed=221491,layouts=64,
             presentation_seed=None,save_to=None):
    """Call a stateless policy exactly once per cell. No prediction is given to another call.

    Free policy(start_rgb, goal_rgb) returns an array shaped (25, 2).
    Menu policy(start_rgb, goal_rgb, menu) returns an integer index.
    Use fresh presentation randomness for actual evaluation. Script runs trusted code.
    """
    if interface not in ('free','menu'):raise ValueError(interface)
    if isinstance(layouts,bool) or not isinstance(layouts,int) or layouts<1:
        raise ValueError('positive integer layout count required')
    d=tight.design(seed=layout_seed,layouts=layouts)
    menus=d['menu']
    chosen=np.empty((layouts,2,2,2,25,2),np.float32)
    keys=list(np.ndindex(chosen.shape[:4]))
    rng=np.random.default_rng(presentation_seed)
    # Treat menu order as part of the observation. Keep it identical
    # throughout each balanced layout while shuffling the trial order.
    trials = rng.permutation(keys)
    if interface == 'menu':
        assert np.array_equal(menus[::2], menus[1::2])
        order = [rng.permutation(menus.shape[1]) for _ in range(layouts)]
    for i,h,j,k in trials:
        row=2*i+h
        r=rooms.Room(0,(0.,0.),float(d['door'][row]))
        pair=(rooms.render(r,d['init'][row,j]),rooms.render(r,d['goal'][row,k]))
        if interface=='free':
            command=policy(*pair)
        else:
            menu=menus[row,order[i]]
            idx=policy(*pair,menu.copy())
            if isinstance(idx,(bool,np.bool_)) or not isinstance(idx,(int,np.integer)) or not 0<=idx<len(menu):
                raise ValueError('return an integer index in the supplied menu')
            command=menu[idx]
        chosen[i,h,j,k]=_actions(command)
    # Compare in each physical cell using the aligned command and the commands
    # from the three neighboring cells that differ in exactly one input.
    result=np.empty((layouts,2,2,2,4,2),bool)
    for i,h,j,k in keys:
        row=2*i+h
        r=rooms.Room(0,(0.,0.),d['door'][row])
        for col,(dh,dj,dk) in enumerate([(0,0,0),(1,0,0),(0,1,0),(0,0,1)]):
            a=chosen[i,h^dh,j^dj,k^dk]
            p=rooms.trajectory(r,d['init'][row,j],a)
            success=np.linalg.norm(p-d['goal'][row,k],axis=1)<16
            result[i,h,j,k,col]=success.any(),success[-1]
    if save_to is not None:
        with Path(save_to).open('xb') as f:
            np.savez_compressed(f,commands=chosen,success=result,
                                **{k:d[k] for k in ('init','goal','door','base')})
    report=dict(layouts=layouts,trials=len(keys),interface=interface,each_omission_limit=.5)
    for rule,x in zip(('any_hit','terminal'),result.transpose(5,0,1,2,3,4)):
        correct=float(x[...,0].mean())
        metrics=dict(matched=correct,margin=correct-.5)
        for i,name in enumerate(FACTORS):
            alt=float(x[...,i+1].mean())
            randomized=.5*(correct+alt)
            assert randomized<=.5+1e-12
            metrics[name]=dict(swapped=alt,independent=randomized,alignment=correct-randomized)
        report[rule]=metrics
    return report

def fixed_wall(start,goal):
    # This lies inside the band for all three possible upper openings.
    s,g=locate(start),locate(goal)
    move=np.ones((25,2),np.float32)
    move[:,0]=1 if s[0]<112 else -1
    y=float(s[1])
    for i in range(25):
        target=92 if i<11 else (98 if i==11 else g[1])
        dy=float(np.clip(target-y,-5,5))
        move[i,1]=dy/5
        y+=dy
    return move

def witness_menu(start,goal,menu):
    a=tight.controller(start,goal)
    return int(np.square(menu-a).sum((1,2)).argmin())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--layouts',type=int,default=64)
    ap.add_argument('--layout-seed',type=int,default=221491)
    ap.add_argument('--presentation-seed',type=int)
    ap.add_argument('--save',type=Path)
    ap.add_argument('example',choices=('witness','blind-wall','menu'))
    q=ap.parse_args()
    methods={'witness':tight.controller,'blind-wall':fixed_wall,'menu':witness_menu}
    print(json.dumps(evaluate(methods[q.example],interface='menu' if q.example=='menu' else 'free',
                layout_seed=q.layout_seed,layouts=q.layouts,presentation_seed=q.presentation_seed,
                save_to=q.save),indent=2))
