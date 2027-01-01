"""Lagged stock risk, active cap and cash hysteresis."""
import numpy as np

def allocate(plan,caps,delay=3):
    z=np.array(plan,dtype=float,copy=True)
    assert len(caps)==len(z) and np.allclose(z.sum(1),1) and z.min()>=0
    pause=False
    streak=0
    for row,cap in zip(z,caps):
        assert 0<=cap<=1
        if row[3]==1:
            pause=True
            streak=0
        elif pause:
            streak+=1
            if streak<delay:
                row[:]=[0,0,0,1]
            else:pause=False
        row[1]+=row[0]*(1-cap)
        row[0]*=cap
    return z
