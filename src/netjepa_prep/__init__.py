"""Net-JEPA preprocessing: raw captures -> on-disk flow datasets.

  netjepa_prep.v1   the original pipeline (Wireshark-style CSV -> 9 + 15 features)
  netjepa_prep.v2   the pcap pipeline (steps 1-8, see docs/PREPROCESSING_V2.md)

This package never imports ``netjepa`` or torch. The model side (``netjepa``)
reads what it writes: v1 parquet splits, or a v2 run directory through
``netjepa_prep.v2.store``.
"""
