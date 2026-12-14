"""Exp 4 source probe, Exp 5 capture identity from host stats, Exp 7 leave-one-source-out, + host-regularised check."""
import numpy as np, pandas as pd, warnings
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from load import load
from feats import *
warnings.filterwarnings("ignore")
df = load()
FS = flow_stats(df); HO = df[HOST].astype(float); FH = pd.concat([FS,HO],axis=1)
NOIAT = [c for c in FS.columns if not (c.startswith("lt_") or c in ("dur","rtt","rtt_valid"))]
FN = FS[NOIAT]
Xseq = seq_matrix(df)
df["zero_iat"] = [any(x==0.0 for x in r.iats[1:]) for r in df.itertuples()]
def hgb(**kw): return HGB(max_iter=300, random_state=0, **kw)
def enc(v): cats = sorted(set(v)); return np.array([cats.index(x) for x in v]), np.array(cats)

print("="*20, "EXP 4: SOURCE PROBE (capture-grouped 3-fold x3, stratified by source)")
def probe(mask, X, label="", repeats=3):
    sub = df[mask]; ys, cats = enc(sub.source.values); g = sub.source_file.values; Xm = X[mask.values] if hasattr(mask,"values") else X[mask]
    acc=[]; bacc=[]
    for r in range(repeats):
        for a,b in StratifiedGroupKFold(3, shuffle=True, random_state=r).split(Xm, ys, g):
            if len(set(ys[a]))<len(cats): continue
            p = hgb().fit(Xm[a], ys[a]).predict(Xm[b]); acc.append(accuracy_score(ys[b],p)); bacc.append(balanced_accuracy_score(ys[b],p))
    maj = pd.Series(ys).value_counts(normalize=True).iloc[0]
    return f"acc {np.mean(acc):.3f}±{np.std(acc):.3f}  bal-acc {np.mean(bacc):.3f}±{np.std(bacc):.3f}  (majority {maj:.3f}, n={mask.sum()}, caps={sub.source_file.nunique()}, {dict(sub.source.value_counts())})"
allm = pd.Series(True, index=df.index); sh = df.traffic_type.isin(SHARED)
for fname, X in [("flow stats (no host)", FS.values), ("flow stats w/o IAT/RTT feats", FN.values), ("flow stats + host", FH.values), ("host only", HO.values), ("first-30 seq matrix", Xseq)]:
    print(f"[all 8 classes]   {fname:30s}", probe(allm, X))
    print(f"[4 shared cls]    {fname:30s}", probe(sh, X))
for c in SHARED:
    m = df.traffic_type==c
    print(f"[{c:18s}] flow stats (no host)         ", probe(m, FS.values))
    print(f"[{c:18s}] flow stats w/o IAT/RTT       ", probe(m, FN.values))
# trivial rule
for c in ["all"]+SHARED:
    sub = df if c=="all" else df[df.traffic_type==c]
    sub = sub[sub.source.isin(["5G","VLC"])]
    if sub.source.nunique()<2: continue
    pred = np.where(sub.zero_iat, "VLC","5G")
    print(f"rule 'any IAT==0 -> VLC' on 5G-vs-VLC [{c}]: acc {accuracy_score(sub.source,pred):.3f} bal-acc {balanced_accuracy_score(sub.source,pred):.3f}")

print("="*20, "EXP 5: CAPTURE IDENTITY FROM HOST STATS")
df["htuple"] = list(map(tuple, df[HOST].round(6).values))
caps_per_tuple = df.groupby("htuple").source_file.nunique()
print(f"distinct host tuples overall: {df.htuple.nunique()} for {df.source_file.nunique()} captures; tuples appearing in >1 capture: {(caps_per_tuple>1).sum()}")
df["tuple_unique_to_cap"] = df.htuple.map(caps_per_tuple)==1
rows=[]
for c in CLASSES:
    sub = df[df.traffic_type==c]
    cpt = sub.groupby("htuple").source_file.nunique()
    # capture probe: flow-level 50/50 within class (captures seen in train), predict capture id
    yc, _ = enc(sub.source_file.values)
    vc = pd.Series(yc).value_counts(); ok = np.isin(yc, vc[vc>=2].index)
    s2 = sub[ok]; yc2 = yc[ok]
    a,b = train_test_split(np.arange(len(s2)), test_size=0.5, stratify=yc2, random_state=0)
    ph = hgb().fit(s2[HOST].values[a], yc2[a]).predict(s2[HOST].values[b])
    fsv = FS.loc[s2.index].values
    pf = hgb().fit(fsv[a], yc2[a]).predict(fsv[b])
    rows.append(dict(cls=c, caps=sub.source_file.nunique(), flows=len(sub), host_tuples=sub.htuple.nunique(),
        tuples_in_1_cap=f"{(cpt==1).sum()}/{len(cpt)}", flows_tuple_identifies_cap=round(sub.tuple_unique_to_cap.mean(),3),
        probe_host_only=round(accuracy_score(yc2[b],ph),3), probe_flowstats=round(accuracy_score(yc2[b],pf),3),
        majority=round(pd.Series(yc2[b]).value_counts(normalize=True).iloc[0],3)))
print(pd.DataFrame(rows).to_string(index=False))
# global capture probe (all 111 captures)
yc, _ = enc(df.source_file.values); vc = pd.Series(yc).value_counts(); ok = np.isin(yc, vc[vc>=2].index)
a,b = train_test_split(np.where(ok)[0], test_size=0.5, stratify=yc[ok], random_state=0)
print("global capture-ID probe (host only, flow-level 50/50, #caps=%d): acc %.3f; majority %.3f" % (len(set(yc[ok])),
      accuracy_score(yc[b], hgb().fit(HO.values[a], yc[a]).predict(HO.values[b])), pd.Series(yc[b]).value_counts(normalize=True).iloc[0]))
# how class-informative are host stats at capture level? 1-NN over captures (leave-one-capture-out) on capture-mean host stats
cap = df.groupby("source_file").agg(cls=("traffic_type","first"), **{h:(h,"median") for h in HOST})
Z = np.log1p(cap[HOST].values); Z = (Z-Z.mean(0))/Z.std(0)
D = np.abs(Z[:,None,:]-Z[None,:,:]).sum(-1); np.fill_diagonal(D, np.inf)
nn = cap.cls.values[D.argmin(1)]
print(f"capture-level leave-one-capture-out 1-NN on log host stats: capture acc {np.mean(nn==cap.cls.values):.3f} (111 captures; majority {cap.cls.value_counts(normalize=True).iloc[0]:.3f})")
print(pd.Series(nn==cap.cls.values, index=cap.cls.values).groupby(level=0).mean().round(2).to_dict())

print("="*20, "EXP 3b: host stats with a heavily regularised GBDT (fixed split + grouped CV)")
y = df.traffic_type.values; yi = pd.Categorical(y, categories=CLASSES).codes; C=np.array(CLASSES); g=df.source_file.values
tr = np.where(df.split!="test")[0]; te = np.where(df.split=="test")[0]
for name, X, kw in [("no host, reg", FS.values, dict(min_samples_leaf=300, max_depth=4, l2_regularization=1.0)),
                    ("+host, reg",  FH.values, dict(min_samples_leaf=300, max_depth=4, l2_regularization=1.0)),
                    ("+log host, reg", np.hstack([FS.values, np.log1p(HO.values)]), dict(min_samples_leaf=300, max_depth=4, l2_regularization=1.0))]:
    fx = metrics(y[te], C[hgb(**kw).fit(X[tr], yi[tr]).predict(X[te])])
    cv = [metrics(y[b], C[hgb(**kw).fit(X[a], yi[a]).predict(X[b])]) for _,_,a,b in grouped_folds(y,g)]
    s = summarize(cv)
    print(f"{name:16s} FIXED acc {fx['acc']:.3f} mF1 {fx['mf1']:.3f} | CV acc {s[0]:.3f}±{s[1]:.3f} mF1 {s[2]:.3f}±{s[3]:.3f}")

print("="*20, "EXP 7: LEAVE-ONE-SOURCE-OUT on shared classes")
def run(train_m, test_m, classes, tag):
    trd = df[train_m & df.traffic_type.isin(classes)]; ted = df[test_m & df.traffic_type.isin(classes)]
    for mname, X, mk in [("kNN k=1 seq", Xseq, lambda: KNeighborsClassifier(1, metric="manhattan", algorithm="brute")),
                         ("GBDT no host", FS.values, hgb), ("GBDT no host, no IAT/RTT", FN.values, hgb), ("GBDT + host", FH.values, hgb)]:
        yt = pd.Categorical(trd.traffic_type, categories=classes).codes
        p = np.array(classes)[mk().fit(X[trd.index], yt).predict(X[ted.index])]
        pc = f1_score(ted.traffic_type, p, labels=classes, average=None, zero_division=0)
        print(f"{tag:28s} {mname:26s} acc {accuracy_score(ted.traffic_type,p):.3f} mF1 {f1_score(ted.traffic_type,p,labels=classes,average='macro',zero_division=0):.3f} per-class " + " ".join(f"{c[:8]}={v:.2f}" for c,v in zip(classes,pc)) + f"  (n_tr={len(trd)}, n_te={len(ted)})")
C3 = ["metaverse","video_conferencing","video_on_demand"]
run(df.source=="VLC", df.source=="5G", C3, "3cls train VLC -> test 5G")
run(df.source=="5G", df.source=="VLC", C3, "3cls train 5G -> test VLC")
run(df.source.isin(["VLC","CG"]), df.source=="5G", SHARED, "4cls train VLC+CG -> test 5G")
run(df.source=="5G", df.source.isin(["VLC","CG"]), SHARED, "4cls train 5G -> test VLC+CG")
# in-distribution reference: grouped CV on the same 3 classes, pooled sources
sub = df[df.traffic_type.isin(C3)]; ys = pd.Categorical(sub.traffic_type, categories=C3).codes
for mname, X in [("GBDT no host", FS.values)]:
    acc=[]; mf=[]
    for r in range(3):
        for a,b in StratifiedGroupKFold(3, shuffle=True, random_state=r).split(sub, ys, sub.source_file):
            p = hgb().fit(X[sub.index[a]], ys[a]).predict(X[sub.index[b]]); acc.append(accuracy_score(ys[b],p)); mf.append(f1_score(ys[b],p,average="macro"))
    print(f"reference: 3cls pooled-source grouped CV {mname}: acc {np.mean(acc):.3f}±{np.std(acc):.3f} mF1 {np.mean(mf):.3f}±{np.std(mf):.3f}")
