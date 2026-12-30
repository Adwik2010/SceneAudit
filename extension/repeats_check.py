"""Paired adaptation repeat audit. Score aligned, map randomized, constant wall."""
from pathlib import Path
import sys
import numpy as np
from training_check import hit,verify_paths,bootstrap,save
root=Path(__file__).resolve().parent

def assess(out,folder):
    bank=dict(np.load(root/'controls/doors/rooms_doors.npz'))
    mid=dict(np.load(root/'adapted/midpoint.npz'))
    rows=[]
    parts=[]
    for run in range(3):
        if run==0:
            raw=dict(np.load(root/'adapted/adaptation.npz'))
            for name in ['fixed','varied']:raw[name+'_mid']=mid[name]
        else:
            raw=dict(np.load(folder/f'repeat{run}.npz'))
            verify_paths(raw,bank)
        effects=[]
        for mode in ('fixed','varied'):
            assert raw[mode+'_loss'].shape==(8,40)
            assert all(np.isfinite(raw[k]).all() for k in (mode,mode+'_mid',mode+'_loss'))
            sel=raw[mode].argmin(-1)
            idx=np.arange(256)
            both=hit(bank,sel).astype(float)
            wrong=hit(bank,sel[idx^1]).astype(float)
            blind=(both+wrong)*.5
            display=np.where(bank['door']==101,idx,idx^1)
            assert np.all(bank['door'][display]==101)
            for feature in ('init','goal','menu','shift'):
                np.testing.assert_array_equal(bank[feature][display],bank[feature])
            constant=hit(bank,sel[display]).astype(float)
            new=hit(mid,raw[mode+'_mid'].argmin(-1)).astype(float)
            top=both[(bank['shift']==0)&(bank['door']==49)].sum()
            bottom=both[(bank['shift']==0)&(bank['door']==101)].sum()
            assert top==256 and bottom==0
            translated=both[bank['shift']==52].sum()
            rows.append(dict(base49=top,base101=bottom,translated=translated,data=748113+run,batch_order=6441+run,arm=mode,correct=both.sum(),
                             other_wall=wrong.sum(),unrelated=blind.sum(),always101=constant.sum(),
                             midpoint=new.sum(),loss_end=raw[mode+'_loss'][-1].mean()))
            effects.append([both,blind,both-blind,constant,new])
            print(rows[-1])
        parts.append([(a-b).reshape(64,-1).mean(1) for a,b in zip(effects[1],effects[0])])
    save(out,'repeats.csv',rows)
    mean=np.mean(parts,axis=0)
    summary=[]
    for key,x in zip(['correct','unrelated','additional','always101','midpoint'],mean):
        low,high=bootstrap(x,6441)
        summary.append(dict(condition=key,mean=x.mean(),lo=low,hi=high))
        print(summary[-1])
    save(out,'repeated_effects.csv',summary)

if __name__=='__main__':
    assess(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else root/'repeated')
