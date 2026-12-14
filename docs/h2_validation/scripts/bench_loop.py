# pure-python mimic of step4 build_flows inner loop cost (no numpy available)
import random, time
n=1_000_000
random.seed(0)
src=[random.randint(0,50) for _ in range(n)]; dst=[random.randint(51,100) for _ in range(n)]
proto=[6]*n; flags=[16]*n; ts=[i*1e-4 for i in range(n)]; seq=[i for i in range(n)]
t0=time.time()
open_flows={}; f_start=[]; fl=[0]*n
for i in range(n):
    a,b,p,t,fg=src[i],dst[i],proto[i],ts[i],flags[i]
    key=(a,b,p) if a<b else (b,a,p)
    pure_syn=(fg&(2|16))==2
    f=open_flows.get(key)
    if f is not None:
        reason=None
        if f[3] is not None: pass
        elif t-f[2]>60: reason='idle'
        elif t-f[1]>=300: reason='active'
        if reason: f=None
    if f is None:
        fid=len(f_start); f=open_flows[key]=[fid,t,t,None,None,0,None]; f_start.append(t)
    fl[i]=f[0]; f[2]=t
    if fg&4: pass
    elif fg&1: pass
print('us/pkt', (time.time()-t0)/n*1e6)
