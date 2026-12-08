import numpy as np
from spatialforge_v14 import fresh_routes as c
from spatialforge_v86.model import encode_actions

def anchor_arrays(actions):
    poses=np.zeros((len(actions),65,3),dtype='f8')
    counts=np.array([len(a) for a in actions],dtype='i2')
    for i,a in enumerate(actions):
        p=c.integrate(a);poses[i,:len(p)]=p;poses[i,len(p):]=p[-1]
    return dict(anchor=encode_actions(actions),base_pose=poses,base_count=counts)
