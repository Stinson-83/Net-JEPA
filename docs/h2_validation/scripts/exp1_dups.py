"""Exp 1: exact duplicate-sequence rates under capture-grouped splits."""
import numpy as np, pandas as pd
from load import load
from feats import CLASSES, grouped_folds
df = load()
def key(row, n, q):
    s = tuple(row.packet_sizes[:n]); d = tuple(row.directions[:n])
    if q is None: return hash((s,d))
    t = tuple(int(round(x/q)) for x in row.iats[:n])
    return hash((s,d,t))
VARIANTS = {"S+D (no IAT)":None, "S+D+IAT@1ms":1e-3, "S+D+IAT@10us":1e-5}
out = []
for nlab,n in [("first30",30),("all",64)]:
    for vlab,q in VARIANTS.items():
        k = np.array([key(r,n,q) for r in df.itertuples()])
        df["k"] = k
        # within-capture redundancy: flow has an identical twin in same capture
        dup_in_cap = df.duplicated(["source_file","k"],keep=False)
        # distinct-sequence fraction
        uniq_frac = df.k.nunique()/len(df)
        def split_stats(tr_idx, te_idx):
            tr = df.iloc[tr_idx]; te = df.iloc[te_idx]
            trk = set(tr.k)
            lab_by_k = tr.groupby("k").traffic_type.agg(lambda s:set(s))
            has = te.k.isin(trk).values
            same = np.array([h and (t in lab_by_k[kk]) for h,t,kk in zip(has,te.traffic_type,te.k)])
            conflict = np.array([h and (lab_by_k[kk]!={t}) for h,t,kk in zip(has,te.traffic_type,te.k)])
            src_tr = tr.groupby("k").source.agg(lambda s:set(s))
            xsrc = np.array([h and (s not in src_tr[kk] or len(src_tr[kk])>1) for h,s,kk in zip(has,te.source,te.k)])
            pcl = {c: has[te.traffic_type.values==c].mean() for c in CLASSES if (te.traffic_type==c).any()}
            return has.mean(), same.mean(), conflict.mean(), pcl
        tr = np.where(df.split!="test")[0]; te = np.where(df.split=="test")[0]
        fx = split_stats(tr,te)
        cv = [split_stats(a,b) for _,_,a,b in grouped_folds(df.traffic_type.values, df.source_file.values)]
        # flow-level random 70/30 split for contrast (the v1 leaky protocol)
        rng = np.random.RandomState(0); perm = rng.permutation(len(df)); cut=int(.7*len(df))
        rnd = split_stats(perm[:cut], perm[cut:])
        out.append(dict(seq=nlab, key=vlab, uniq_frac=uniq_frac, within_cap_dup=dup_in_cap.mean(),
            fixed_dup=fx[0], fixed_dup_samelabel=fx[1], fixed_dup_conflict=fx[2],
            cv_dup=np.mean([c[0] for c in cv]), cv_dup_sd=np.std([c[0] for c in cv]),
            cv_samelabel=np.mean([c[1] for c in cv]),
            flowrandom_dup=rnd[0],
            **{f"fixed_{c}":fx[3].get(c,np.nan) for c in CLASSES},
            **{f"cv_{c}":np.nanmean([x[3].get(c,np.nan) for x in cv]) for c in CLASSES}))
        if nlab=="first30" and vlab=="S+D+IAT@1ms":
            df["k_main"]=k
r = pd.DataFrame(out)
pd.set_option("display.width",250); pd.set_option("display.max_columns",50)
print(r[["seq","key","uniq_frac","within_cap_dup","fixed_dup","fixed_dup_samelabel","fixed_dup_conflict","cv_dup","cv_dup_sd","cv_samelabel","flowrandom_dup"]].round(3).to_string())
print("\nPer-class % test flows with exact duplicate in train (fixed split / CV mean):")
print(r[["seq","key"]+[f"fixed_{c}" for c in CLASSES]].round(3).to_string())
print(r[["seq","key"]+[f"cv_{c}" for c in CLASSES]].round(3).to_string())
# within-capture redundancy per class, first30 S+D+IAT@1ms
df["dupcap"] = df.duplicated(["source_file","k_main"],keep=False)
print("\nwithin-capture dup rate per class (first30, 1ms):"); print(df.groupby("traffic_type").dupcap.mean().round(3))
# most common sequence
vc = df.k_main.value_counts(); top = vc.index[0]
print("top sequence count:", vc.iloc[0], df[df.k_main==top][["traffic_type","source"]].value_counts().head())
r.to_csv("exp1_results.csv",index=False)
