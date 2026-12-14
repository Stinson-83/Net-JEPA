"""Simulate capture-grouped fold assignment for the Net-JEPA data counts (pure Python).

Groups follow ARCHITECTURE_PROPOSAL F26/F36: captures, web grouped by site (6),
cloud gaming (xbox) grouped by game (3).  Two stratification targets are tried:
  cat : StratifiedGroupKFold-like greedy on the 8 categories (what the plan says)
  app : stratify on app x source unit (round-robin, best case)
Group sizes (flows) are drawn lognormal around v1's ~260 flows/capture because
sklearn's StratifiedGroupKFold balances sample counts, not group counts.
"""
import random, statistics, math, sys
from collections import defaultdict, Counter

CAT = {
 'web':'web','spotify':'audio','teams':'vc','netflix':'vod','prime':'vod','roblox':'meta','youtube':'vod',
 'xbox':'cg',
 'KT_GameBox':'cg','Zepeto':'meta','GeForce_Now':'cg','Battleground':'og','Teamfight_Tactics':'og',
 'YouTube_Live':'live','Naver_NOW':'live','Zoom':'vc','MS_Teams':'vc','AfreecaTV':'live',
 'Netflix':'vod','YouTube':'vod','Roblox':'meta','Google_Meet':'vc'}
SRC = {k:'VLC' for k in ['web','spotify','teams','netflix','prime','roblox','youtube']}
SRC['xbox']='CG'
for k in CAT:
    SRC.setdefault(k,'5G')
NGROUPS = {'web':6,'spotify':6,'teams':6,'netflix':4,'prime':4,'roblox':3,'youtube':3,'xbox':3,
 'KT_GameBox':10,'Zepeto':10,'GeForce_Now':9,'Battleground':9,'Teamfight_Tactics':9,'YouTube_Live':5,
 'Naver_NOW':4,'Zoom':3,'MS_Teams':2,'AfreecaTV':2,'Netflix':1,'YouTube':1,'Roblox':1,'Google_Meet':1}
CAPTURES = dict(NGROUPS); CAPTURES['web']=14; CAPTURES['xbox']=5

def make_groups(rng):
    gs=[]
    for app,n in NGROUPS.items():
        for i in range(n):
            size = max(20,int(rng.lognormvariate(math.log(220),0.8)))
            gs.append(dict(app=app,cat=CAT[app],src=SRC[app],size=size,id=f'{app}#{i}'))
    return gs

def sgkf(groups,k,rng,key):
    """Greedy StratifiedGroupKFold (sklearn algorithm) on label `key`, sample-weighted."""
    labels=sorted({g[key] for g in groups}); L={l:i for i,l in enumerate(labels)}
    tot=Counter(); [tot.__setitem__(g[key],tot[g[key]]+g['size']) for g in groups]
    order=groups[:]; rng.shuffle(order)
    # sklearn sorts by -std of the per-group label-count vector (bigger groups first), stable
    def gstd(g):
        v=[0]*len(labels); v[L[g[key]]]=g['size']; return statistics.pstdev(v)
    order.sort(key=lambda g:-gstd(g))
    fold_counts=[[0]*len(labels) for _ in range(k)]; fold_n=[0]*k; assign={}
    for g in order:
        best=None
        for f in range(k):
            fold_counts[f][L[g[key]]]+=g['size']
            # mean over labels of std across folds of the per-fold fraction
            ev=statistics.mean(statistics.pstdev([fold_counts[ff][j]/tot[labels[j]] for ff in range(k)]) for j in range(len(labels)))
            fold_counts[f][L[g[key]]]-=g['size']
            cand=(ev,fold_n[f])
            if best is None or cand<best[0]: best=(cand,f)
        f=best[1]; assign[g['id']]=f; fold_counts[f][L[g[key]]]+=g['size']; fold_n[f]+=g['size']
    return assign

def evaluate(k,key,reps=300,seed=0):
    rng=random.Random(seed)
    miss_test=defaultdict(int)       # unit absent from a test fold
    miss_train=defaultdict(int)      # unit absent from training (after 1 val group/category)
    cat_test_min=defaultdict(lambda:99); cat_val=defaultdict(list); unit_train_groups=defaultdict(list)
    vod_app_missing_test=0; test_caps=[]; n_folds=0
    for r in range(reps):
        gs=make_groups(rng); a=sgkf(gs,k,rng,key)
        for f in range(k):
            n_folds+=1
            test=[g for g in gs if a[g['id']]==f]; train=[g for g in gs if a[g['id']]!=f]
            test_caps.append(sum(CAPTURES[g['app']]/NGROUPS[g['app']] for g in test))
            # validation: one group per category from train if category has >=3 train groups
            bycat=defaultdict(list)
            for g in train: bycat[g['cat']].append(g)
            val=set()
            for c,lst in bycat.items():
                if len(lst)>=3:
                    v=rng.choice(lst); val.add(v['id'])
                cat_val[c].append(1 if len(lst)>=3 else 0)
            tr=[g for g in train if g['id'] not in val]
            tu=Counter(g['app'] for g in test); tru=Counter(g['app'] for g in tr)
            for app in NGROUPS:
                if tu[app]==0: miss_test[app]+=1
                if tru[app]==0: miss_train[app]+=1
                unit_train_groups[app].append(tru[app])
            tc=Counter(g['cat'] for g in test)
            for c in set(CAT.values()): cat_test_min[c]=min(cat_test_min[c],tc[c])
    out=[]
    out.append(f'\n=== k={k} stratify={key} reps={reps} ({n_folds} folds) ===')
    out.append(f'test captures per fold: mean {statistics.mean(test_caps):.1f} (min {min(test_caps):.0f}, max {max(test_caps):.0f})')
    out.append('unit (source, groups): %folds unit absent from TEST | %folds absent from TRAIN(after val) | mean train groups')
    broken=0
    for app in sorted(NGROUPS,key=lambda x:(SRC[x],-NGROUPS[x])):
        mt=100*miss_test[app]/n_folds; mr=100*miss_train[app]/n_folds
        if mt>0.5: broken+=1
        out.append(f'  {app:18s} {SRC[app]:3s} g={NGROUPS[app]:2d} cat={CAT[app]:5s}  test-absent {mt:5.1f}%  train-absent {mr:5.1f}%  train-groups {statistics.mean(unit_train_groups[app]):.2f}')
    out.append(f'units absent from at least some test folds: {broken} of {len(NGROUPS)}')
    out.append('categories: min test groups in any fold | %folds with a validation group')
    for c in sorted(set(CAT.values())):
        out.append(f'  {c:6s} min-test {cat_test_min[c]}  val-available {100*statistics.mean(cat_val[c]):.0f}%')
    return '\n'.join(out)

if __name__=='__main__':
    for k in (5,3):
        for key in ('cat','app'):
            print(evaluate(k,key,reps=int(sys.argv[1]) if len(sys.argv)>1 else 200))
