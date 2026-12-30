import numpy as np

def visible(states):
    a=states[...,4,None]
    u=np.array([-60,60,-60,60,-15,15,-15,15])
    v=np.array([0,0,30,30,30,30,120,120])
    x=states[...,2,None]+np.cos(a)*u-np.sin(a)*v
    y=states[...,3,None]+np.sin(a)*u+np.cos(a)*v
    return (np.abs(states[...,:2]-256)<=241).all(axis=-1) & ((np.abs(x-256)<=256)&(np.abs(y-256)<=256)).all(axis=-1)
