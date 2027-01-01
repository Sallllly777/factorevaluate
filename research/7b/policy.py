"""Frozen decisions. No test labels, dates or stock identifiers are arguments."""
import random
ARMS="CUMNSF"
def rule(task):
    # Project known effects to related unseen mechanisms. Clip old daily priors.
    g=[row[0]-.2*max(row[2],0) for row in task["t"]]
    a,b,c,d=g
    priors={op:min(1,max(-1,gain)) for op,gain,_,_ in task["h"]}
    predicted=[.5*a,b,-b,.25*a,.5*(a+b),.5*(a+c),.5*(b+d),.35*a]
    return sorted(range(4,12),key=lambda j:-(predicted[j-4]+priors.get(j,0)))

def propose(arm,task,first,second,key):
    fallback=rule(task)
    if arm=="C":return fallback[:2]
    if arm=="U":return random.Random(str(key)).sample(range(4,12),2)
    if arm=="F":return (first[:2] or fallback[:2])
    if arm not in "MNS":raise ValueError(arm)
    intersection=set(first[:2])&set(second[:2])
    return sorted(fallback,key=lambda j:j not in intersection)[:2]

def approved(train,review):
    return train>0 and review[0]>0 and review[2]<=25 and review[0]>.2*max(review[2],0)

def deploy(train,review):
    # Do not substitute an entire book if its interactions erase the gains.
    return all(row[0]>.2*max(row[2],0) for row in (train,review))

def exposure(changes,t):
    # PnL at signal s is known on s+2, so at t the final included element is t-2.
    if t<21:return 1.
    end=t-1
    recent=sum(changes[end-20:end])
    longer=sum(changes[max(0,end-60):end])
    if recent<-.05:return 0.
    if recent<-.02 or (recent<0 and longer<-.04):return .5
    return 1.
