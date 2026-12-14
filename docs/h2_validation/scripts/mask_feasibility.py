# Is the plan's span-masking rule satisfiable for each flow length L?
# M=1 if L<12, 2 if 12<=L<32, 3 if L>=32; span=max(1,round(U*L)), U~U[0.10,0.20]; total in [25%,40%]
import random
def M(L): return 1 if L<12 else 2 if L<32 else 3
random.seed(0)
bad=[]
for L in range(1,65):
    ok=0; trials=20000
    for _ in range(trials):
        spans=[max(1,round(random.uniform(.1,.2)*L)) for _ in range(M(L))]
        f=sum(spans)/L
        if .25<=f<=.40 and sum(spans)<=L: ok+=1
    p=ok/trials
    if p<0.5: bad.append((L,round(p,4)))
print("L with acceptance prob <50% (L, p):", bad)
