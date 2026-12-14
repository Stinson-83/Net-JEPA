import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
HOST = ["n_dst_ips","n_dst_ports","n_src_ports","conn_per_sec"]
CLASSES = ["audio_streaming","cloud_gaming","live_streaming","metaverse","online_gaming",
           "video_conferencing","video_on_demand","web_browsing"]
SHARED = ["cloud_gaming","metaverse","video_conferencing","video_on_demand"]
N = 30
def seq_matrix(df, n=N):
    """kNN input: sizes/1500, log1p(iat ms)/log1p(1e5), direction (+1 up/-1 down, 0 pad)."""
    m = len(df); S = np.zeros((m,n)); T = np.zeros((m,n)); Dm = np.zeros((m,n))
    for i,(s,t,d) in enumerate(zip(df.packet_sizes, df.iats, df.directions)):
        k = min(n,len(s))
        S[i,:k] = np.minimum(np.array(s[:k]),1500)/1500.0
        T[i,:k] = np.log1p(np.array(t[:k])*1000.0)/np.log1p(1e5)
        Dm[i,:k] = np.array(d[:k])
    return np.hstack([S,T,Dm])
def signed_sizes(df, n=N):
    m = len(df); X = np.zeros((m,n))
    for i,(s,d) in enumerate(zip(df.packet_sizes, df.directions)):
        k=min(n,len(s)); X[i,:k] = np.array(s[:k])*np.array(d[:k])
    return X
def flow_stats(df):
    rows = []
    for s,t,d in zip(df.packet_sizes, df.iats, df.directions):
        s=np.array(s,float); t=np.array(t,float); d=np.array(d)
        up = s[d>0]; dn = s[d<0]; lt = np.log1p(t*1000)
        r = dict(n_pkts=len(s), s_mean=s.mean(), s_std=s.std(), s_min=s.min(), s_max=s.max(),
                 s_med=np.median(s), s_q25=np.percentile(s,25), s_q75=np.percentile(s,75),
                 frac_up=(d>0).mean(), bytes_up=up.sum(), bytes_dn=dn.sum(),
                 up_mean=up.mean() if len(up) else 0, dn_mean=dn.mean() if len(dn) else 0,
                 dur=t.sum(), lt_mean=lt.mean(), lt_std=lt.std(), lt_max=lt.max(), lt_med=np.median(lt),
                 n_dir_changes=int((np.diff(d)!=0).sum()))
        for j in range(10):
            r[f"ss{j}"] = s[j]*d[j] if j < len(s) else 0
        rows.append(r)
    X = pd.DataFrame(rows, index=df.index)
    for c in ["protocol_id","rtt","rtt_valid","syn_count","fin_count","rst_count"]:
        X[c] = df[c].astype(float)
    return X
def grouped_folds(y, groups, n_splits=3, repeats=3):
    for r in range(repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=r)
        for f,(tr,te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
            yield r,f,tr,te
def metrics(yt, yp, labels=CLASSES):
    pc = f1_score(yt, yp, labels=labels, average=None, zero_division=0)
    present = [l in set(yt) for l in labels]
    return dict(acc=accuracy_score(yt,yp),
                mf1=f1_score(yt,yp,labels=[l for l,p in zip(labels,present) if p],average="macro",zero_division=0),
                pc={l:(v if p else np.nan) for l,v,p in zip(labels,pc,present)})
def summarize(ms, labels=CLASSES):
    a = np.array([m["acc"] for m in ms]); f = np.array([m["mf1"] for m in ms])
    pc = {l: np.nanmean([m["pc"][l] for m in ms]) for l in labels}
    pcs = {l: np.nanstd([m["pc"][l] for m in ms]) for l in labels}
    return a.mean(), a.std(), f.mean(), f.std(), pc, pcs
