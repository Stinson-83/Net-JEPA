# Analytic power for paired capture-level comparisons and Nadeau-Bengio tests (pure Python).
from statistics import NormalDist
N=NormalDist()
groups={'web':6,'audio':6,'vc':12,'vod':13,'meta':14,'cg':22,'live':11,'og':18}  # groups per category (web by site, xbox by game)
n_eff=64/sum(1/n for n in groups.values())
caps_all=sum(groups.values())
print(f'macro-weighted effective n of test groups (all {caps_all} groups pooled OOF): {n_eff:.1f}')
shared={'vc':12,'vod':13,'meta':14,'cg':22}
n_eff_sh=16/sum(1/n for n in shared.values()); print(f'shared-class (4 cats) effective n: {n_eff_sh:.1f}')
for sd in (0.10,0.15,0.20):
    for a,lab in ((0.05,'alpha .05'),(0.05/20,'Bonferroni m=20'),(0.05/91,'Bonferroni m=91')):
        z=N.inv_cdf(1-a/2)+N.inv_cdf(0.8)
        print(f'  per-group diff SD {sd:.2f}, {lab:16s}: MDE(80%) all={z*sd/n_eff**0.5:.3f}  shared-only={z*sd/n_eff_sh**0.5:.3f}')
# Nadeau-Bengio corrected resampled t: var = (1/J + n_test/n_train) s^2 ; t-quantiles hardcoded
tq={2:(4.303,1.061),4:(2.776,0.941),8:(2.306,0.889),14:(2.145,0.868)}
for k,r in ((3,1),(3,5),(5,1),(5,3)):
    J=k*r; ratio=1/(k-1); df=J-1
    tc,tp=tq.get(df,(2.145,0.868))
    f=(1/J+ratio)**0.5
    for s in (0.02,0.03,0.05):
        print(f'NB k={k} r={r} J={J} df={df}: fold-diff SD {s:.2f} -> MDE ~ {(tc+tp)*f*s:.3f}')
