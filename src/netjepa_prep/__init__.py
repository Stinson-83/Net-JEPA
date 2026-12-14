"""Net-JEPA preprocessing: raw captures -> on-disk per-flow datasets.

  netjepa_prep.v2   the pcap pipeline (steps 1-8, see docs/PREPROCESSING_V2.md)

This package never imports ``netjepa`` or torch. The model side (``netjepa``)
reads what it writes: a v2 run directory, through ``netjepa_prep.v2.store``.
"""
