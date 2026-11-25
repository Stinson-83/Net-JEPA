# Net-JEPA

Encrypted network-traffic classification from packet metadata only: no payload,
no IP addresses, no hostnames as model input.

- **Problem Statement Number** - 2
- **Problem Statement Title** - Context-Aware Flow Embeddings for Adaptive AI based Network Traffic Classification
- **Team name** - FlowState
- **Team members (Names)** - Archisman Dhar, Kritik Gupta
- **Institute/College Name** - Indian Institute of Technology Kanpur

> **This branch is the rebuild.** It contains only the new pcap pipeline
> (preprocessing v2) and the model. The original system is on `main`: the v1
> CSV pipeline, the published 80.7 % model, the inference server and the Signal
> Atlas web UI. Use `main` to reproduce the submitted results.

## Status

* Preprocessing v2 and training on its output are implemented and tested on
  synthetic pcaps only. They have **not yet been run on the real datasets**.
* The application (pcap in → per-flow classification → per-app distribution)
  and the multi-dataset support are **proposed, not built**. See
  [docs/ARCHITECTURE_PROPOSAL.md](docs/ARCHITECTURE_PROPOSAL.md).

## Layout

```
src/netjepa_prep/       PREPROCESSING — raw pcaps -> per-flow tensors (no torch; never imports netjepa)
  v2/                   steps 1-8: inventory, parse/decap, clean, flows, labels, features, splits, checks
  configs/              preprocessing_v2.yaml (every threshold), domains.yaml (empty by design)
src/netjepa/            MODEL — reads netjepa_prep's run directory
  datasets/v2.py        torch dataset + samplers over a run directory
  adapters/v2.py        Net-JEPA model on v2 inputs (+ burst encoder)
  model/ loss/ downstream/ training/   architecture, VICReg / SupCon, pooling, masking
  scripts/train_v2.py   phase 1 (JEPA pretraining) -> 2b (SupCon) -> 3 (kNN)
tests/                  synthetic-pcap tests per step, package boundary, model side
docs/                   PREPROCESSING_V2.md (method), ARCHITECTURE_PROPOSAL.md (plan)
```

## Quick start

```bash
make install              # or: make install-prep  (preprocessing only, no torch)
make test

make prep RAW=/path/to/raw                     # steps 1-7 -> data/processed_v2/<run_id>/
# write src/netjepa_prep/configs/domains.yaml from <run>/reports/step5_sni_dns_discovery.csv, then
python -m netjepa_prep.v2.cli run --run-dir data/processed_v2/<run_id> --steps 5,7
make checks RUN=data/processed_v2/<run_id>
make train  RUN=data/processed_v2/<run_id> DEVICE=cuda
```

`RAW` holds one folder per source (`sources.*.root` in the config). Details,
parameters and what is still to do: [docs/PREPROCESSING_V2.md](docs/PREPROCESSING_V2.md).

## Datasets

None are included in the repository.

| Dataset | Source | Licence |
|---|---|---|
| 5G Traffic Dataset (Choi, Kim, Ko) | IEEE DataPort, DOI 10.21227/ewhk-n061 | "Unknown"; review its terms before reuse |
| VLC / Valencia traffic captures | Zenodo record 15121418 | CC-BY-4.0 |
| Cloud-Gaming Network Telemetry | Kaggle `carloshfm/cloud-gaming-network-telemetry` | BSD-3-Clause |

## Attribution

Original work, building on:

- **I-JEPA** (Assran et al., 2023) and **V-JEPA** (2024): joint-embedding
  predictive architecture and masking.
- **VICReg** (Bardes, Ponce, LeCun, 2022): pretraining loss.
- **Supervised Contrastive Learning** (Khosla et al., 2020): fine-tuning.
- **Horowicz, Shapira, Shavitt** (IEEE TNSM 2024): network-behaviour
  augmentations.
- **FlowXpert** (Zha et al., 2025): host-behaviour context features (used here
  past-only).
- **TrafficScope** (Zhao et al., KDD 2025): temporal × context cross-attention
  fusion.

The papers behind each preprocessing step are listed in
[docs/PREPROCESSING_V2.md](docs/PREPROCESSING_V2.md).

## Licence

Apache-2.0 (see [LICENSE](LICENSE)).
