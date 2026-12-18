"""CESNET-QUIC22 (XS) -> unlabelled first-30-packet sequences in the v2 X layout, for pretraining only
(Stage 4 item 3c; exploratory). Labels and every non-sequence field are dropped.

X columns (v2 schema): 0 size = min(payload + 28, 1500) / 1500 (IP total length approximated as UDP
payload + IPv4 + UDP headers), 1 dir (+1 client -> server, -1 back), 2 iat = log1p(ms) / 10 (0 for
the first packet), 3 first, 4-7 TCP flags = 0, 9 proto UDP = 1 (QUIC is UDP; availability mode
no_flags_payload merges QUIC into UDP anyway), others 0. Sequences are padded to 64.

Run in its own environment (cesnet-datazoo needs Python >= 3.10):
  python scripts/stage4/cesnet_to_npz.py DATA_ROOT OUT.npz [N=200000]
"""
import sys

import numpy as np

if __name__ == '__main__':
    from cesnet_datazoo.datasets import CESNET_QUIC22
    from cesnet_datazoo.config import DatasetConfig, AppSelection
    root, out = sys.argv[1], sys.argv[2]
    n_want = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000
    ds = CESNET_QUIC22(root, size='XS')
    cfg = DatasetConfig(dataset=ds, apps_selection=AppSelection.ALL_KNOWN,
                        train_period_name=ds.default_train_period_name, need_val_set=False, need_test_set=False,
                        train_size=n_want, random_state=0, use_packet_histograms=False, use_tcp_features=False,
                        return_other_fields=False, return_tensors=False)
    ds.set_dataset_config_and_initialize(cfg)
    df = ds.get_train_df(flatten_ppi=False)
    ppi = np.stack(df['PPI'].to_numpy()).astype(np.float32)          # [N, 3, 30]: IPT ms, DIR, SIZE
    ipt, dr, size = ppi[:, 0], ppi[:, 1], ppi[:, 2]
    valid = size > 0
    N = len(ppi)
    X = np.zeros((N, 64, 13), np.float32)
    M = np.zeros((N, 64), bool)
    X[:, :30, 0] = np.minimum(size + 28, 1500) / 1500
    X[:, :30, 1] = np.where(dr > 0, 1, -1)
    X[:, :30, 2] = np.log1p(np.maximum(ipt, 0)) / 10
    X[:, 0, 2] = 0
    X[:, 0, 3] = 1
    X[:, :30, 9] = 1
    M[:, :30] = valid
    X *= M[..., None]
    keep = M.sum(1) >= 8
    np.savez_compressed(out, X=X[keep], X_mask=M[keep])
    print(f'{keep.sum()} of {N} sequences with >= 8 packets written to {out}')
