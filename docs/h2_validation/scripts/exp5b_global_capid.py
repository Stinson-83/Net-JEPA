"""Exp 5b: global capture-ID from host stats with 1-NN (flow-level 50/50 within captures)."""
import numpy as np, pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from load import load
from feats import HOST
df = load(); yc = pd.factorize(df.source_file)[0]
vc = pd.Series(yc).value_counts(); ok = np.where(np.isin(yc, vc[vc>=2].index))[0]
a,b = train_test_split(ok, test_size=0.5, stratify=yc[ok], random_state=0)
X = np.log1p(df[HOST].values.astype(float))
p = KNeighborsClassifier(1).fit(X[a], yc[a]).predict(X[b])
print(f"global capture-ID (1-NN on log host stats, {len(set(yc[ok]))} captures): acc {np.mean(p==yc[b]):.3f}; majority {pd.Series(yc[b]).value_counts(normalize=True).iloc[0]:.3f}")
