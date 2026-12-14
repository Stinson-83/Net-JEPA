"""Check for packet-doubling artifact: consecutive identical (size,dir) with IAT==0."""
import numpy as np
from load import load
df = load()
def paired(r):
    s,t,d = r.packet_sizes, r.iats, r.directions
    n = len(s)//2*2
    if n < 2: return False
    return all(s[i]==s[i+1] and d[i]==d[i+1] and t[i+1]==0.0 for i in range(0,n,2))
def zero_iat_frac(r): return np.mean([x==0.0 for x in r.iats[1:]]) if len(r.iats)>1 else 0
df["paired"] = [paired(r) for r in df.itertuples()]
df["z"] = [zero_iat_frac(r) for r in df.itertuples()]
print(df.groupby(["source","traffic_type"]).agg(paired=("paired","mean"), zero_iat=("z","mean"), n=("z","size")).round(3))
print(df.groupby("source").agg(paired=("paired","mean"), zero_iat=("z","mean"), npk=("n_pkts","median"), rtt_valid=("rtt_valid","mean"), rtt_med=("rtt","median")).round(4))
print(df.groupby(["source","protocol_id"]).size())
