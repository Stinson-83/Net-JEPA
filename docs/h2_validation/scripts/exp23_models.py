"""Exp 2 (kNN), Exp 3 (GBDT w/o and with host stats), Exp 6 (per-class, shared vs single-source)."""
import numpy as np, pandas as pd, json, warnings
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from load import load
from feats import *
warnings.filterwarnings("ignore")
df = load()
y = df.traffic_type.values; g = df.source_file.values
yi = pd.Categorical(y, categories=CLASSES).codes; C = np.array(CLASSES)
Xseq = seq_matrix(df); Xss = signed_sizes(df)
FS = flow_stats(df); FH = pd.concat([FS, df[HOST].astype(float)], axis=1); HO = df[HOST].astype(float)
# exact-dup flag (first30 sizes+dirs+IAT@1ms) for dup/non-dup breakdown, fixed split
keys = np.array([hash((tuple(r.packet_sizes[:30]),tuple(r.directions[:30]),tuple(int(round(x/1e-3)) for x in r.iats[:30]))) for r in df.itertuples()])
def knn(k, X): return lambda: KNeighborsClassifier(n_neighbors=k, metric="manhattan", algorithm="brute", n_jobs=-1), X
def gbdt(X): return lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, random_state=0), X
MODELS = {
 "kNN k=1 L1 (S,logIAT,D)": knn(1,Xseq), "kNN k=5 L1 (S,logIAT,D)": knn(5,Xseq),
 "kNN k=1 L1 signed sizes": knn(1,Xss), "kNN k=5 L1 signed sizes": knn(5,Xss),
 "GBDT flow stats (no host)": gbdt(FS.values), "GBDT flow stats + host": gbdt(FH.values),
 "GBDT host stats only": gbdt(HO.values),
}
res = {}
tr = np.where(df.split!="test")[0]; te = np.where(df.split=="test")[0]
dup_te = np.isin(keys[te], set(keys[tr])) if False else np.array([k in set(keys[tr]) for k in keys[te]])
for name,(mk,X) in MODELS.items():
    m = mk().fit(X[tr], yi[tr]); p = C[m.predict(X[te])]
    fx = metrics(y[te], p)
    fx["acc_dup"] = float((p[dup_te]==y[te][dup_te]).mean()); fx["acc_nondup"] = float((p[~dup_te]==y[te][~dup_te]).mean())
    cv = []
    for r,f,a,b in grouped_folds(y, g):
        mm = mk().fit(X[a], yi[a]); cv.append(metrics(y[b], C[mm.predict(X[b])]))
    res[name] = dict(fixed=fx, cv=summarize(cv))
    s = res[name]["cv"]
    print(f"{name:32s} FIXED acc {fx['acc']:.3f} mF1 {fx['mf1']:.3f} (dup {fx['acc_dup']:.3f}/nondup {fx['acc_nondup']:.3f}) | CV acc {s[0]:.3f}±{s[1]:.3f} mF1 {s[2]:.3f}±{s[3]:.3f}", flush=True)
print(f"\nfixed split: {dup_te.mean():.3f} of test flows have exact first30 dup in train")
print("\nPer-class F1 (fixed split):")
print(pd.DataFrame({n:r["fixed"]["pc"] for n,r in res.items()}).round(3).to_string())
print("\nPer-class F1 (grouped CV mean):")
print(pd.DataFrame({n:r["cv"][4] for n,r in res.items()}).round(3).to_string())
print("\nPer-class F1 (grouped CV std):")
print(pd.DataFrame({n:r["cv"][5] for n,r in res.items()}).round(3).to_string())
for lab,cl in [("shared",SHARED),("single-source",[c for c in CLASSES if c not in SHARED])]:
    print(lab, {n: (round(np.mean([r['fixed']['pc'][c] for c in cl]),3), round(np.mean([r['cv'][4][c] for c in cl]),3)) for n,r in res.items()})
json.dump({n:{"fixed":{k:v for k,v in r["fixed"].items()},"cv":list(r["cv"])} for n,r in res.items()}, open("exp23_results.json","w"), default=float, indent=1)
