import glob, json, os, numpy as np, pandas as pd
D = "<main checkout>/data/traffic_csvs"
def source_of(p):
    q = p.lower()
    if "/vlc" in q or "valencia" in q or "/vlc_" in q: return "VLC"
    if "cloud-gaming" in q or "cloud_gaming_network" in q or "xbox" in q or "/cg" in q: return "CG"
    return "5G"
def load():
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(D+"/*.csv"))], ignore_index=True)
    for c in ["packet_sizes","iats","directions"]:
        df[c] = df[c].map(json.loads)
    df["source"] = df.source_file.map(source_of)
    df["n_pkts"] = df.packet_sizes.map(len)
    return df
if __name__ == "__main__":
    df = load()
    print(df.shape)
    print(df.groupby(["traffic_type","source"]).agg(flows=("app","size"),caps=("source_file","nunique")))
    print(df.groupby(["source","app"]).source_file.nunique())
    print(df.source_file.str.replace(r"[^/]+$","",regex=True).value_counts())
    print(df.groupby("source_file").split.nunique().max(), df.groupby("split").source_file.nunique())
    hc=["n_dst_ips","n_dst_ports","n_src_ports","conn_per_sec"]
    print("host tuples per capture:", df.groupby("source_file")[hc].nunique().describe())
    print(df.n_pkts.describe())
