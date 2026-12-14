import random
random.seed(0)
def M_of(L,four=False):
    if L<12: return 1
    if L<32: return 2
    return 4 if (four and L==64) else 3
def run(L,four=False,N=20000):
    M=M_of(L,four); acc=0; fr=0; tmin=99; tmax=0
    for _ in range(N):
        sp=[max(1,round(random.uniform(.1,.2)*L)) for _ in range(M)]
        t=sum(sp); tmin=min(tmin,t); tmax=max(tmax,t)
        if 0.25*L<=t<=0.40*L and L-t>=4:
            acc+=1; fr+=t/L
    return M,acc/N,(fr/acc if acc else float('nan')),tmin,tmax
for L in range(5,65):
    M,p,f,a,b=run(L)
    print("L=%2d M=%d P(accept)=%.3f mean_frac=%.3f tot=[%d,%d]"%(L,M,p,f,a,b))
print("L=64 M=4", run(64,True))
