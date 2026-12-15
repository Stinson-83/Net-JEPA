"""Adapter that runs the Net-JEPA model (``netjepa.model``, unchanged) on v2 tensors.

  * temporal encoder input: X (15 per packet instead of 9), X_mask as the
    key-padding mask;
  * context encoder input: concat(S, H, P [, burst embedding]) instead
    of the original 15-d flow context; with ``use_host_context=False`` P is left out
    (no host features at all);
  * B is encoded by a small MLP or a 1-layer Transformer (masked mean pooled)
    and appended to the context — config ``burst_encoder: none | mlp | transformer``.

``NetJEPA`` already takes ``packet_feat_dim`` and ``flow_ctx_dim`` as
constructor arguments, so the model code needs no change. The known model-side issues
(masking after the encoder, VICReg terms on the stop-grad target, inert
DBSCAN) are deliberately left as they are."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..model.netjepa import NetJEPA


class BurstEncoder(nn.Module):
    def __init__(self, in_dim: int = 4, out_dim: int = 32, kind: str = 'mlp', n_heads: int = 4):
        super().__init__()
        self.kind = kind
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
        self.layer = (nn.TransformerEncoderLayer(out_dim, n_heads, 2 * out_dim, batch_first=True, norm_first=True)
                      if kind == 'transformer' else None)

    def forward(self, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.proj(b)                                        # (B, K, D)
        if self.layer is not None:
            empty = ~mask.any(dim=1)
            kpm = ~mask
            kpm[empty, 0] = False                               # avoid all-masked rows (NaN)
            h = self.layer(h, src_key_padding_mask=kpm)
        w = mask.float().unsqueeze(-1)
        return (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)  # masked mean -> (B, D)


class NetJEPAV2(nn.Module):
    """NetJEPA + the v2 context adapter. Every method takes a batch dict
    from ``FlowDatasetV2`` (already on the right device)."""

    def __init__(self, shapes: dict, burst_encoder: str = 'mlp', burst_dim: int = 32,
                 use_host_context: bool = True, **model_kwargs):
        super().__init__()
        self.burst = None if burst_encoder == 'none' else BurstEncoder(shapes['B'][1], burst_dim, burst_encoder)
        self.use_host_context = use_host_context            # False: P (host features) is not an input at all
        ctx_dim = (shapes['S'][0] + shapes['H'][0] + (shapes['P'][0] if use_host_context else 0)
                   + (burst_dim if self.burst else 0))
        self.core = NetJEPA(packet_feat_dim=shapes['X'][1], flow_ctx_dim=ctx_dim, **model_kwargs)

    def context(self, batch: dict) -> torch.Tensor:
        parts = [batch['S'], batch['H']] + ([batch['P']] if self.use_host_context else [])
        if self.burst is not None:
            parts.append(self.burst(batch['B'], batch['B_mask']))
        return torch.cat(parts, dim=-1)

    def forward_online(self, batch: dict, degraded: bool = False) -> torch.Tensor:
        x, m = (batch['X_deg'], batch['X_deg_mask']) if degraded else (batch['X'], batch['X_mask'])
        return self.core.forward_online(x, self.context(batch), m)

    @torch.no_grad()
    def forward_target(self, batch: dict) -> torch.Tensor:
        return self.core.forward_target(batch['X'], self.context(batch), batch['X_mask'])

    def forward_downstream(self, batch: dict) -> torch.Tensor:
        return self.core.forward_downstream(batch['X'], self.context(batch), batch['X_mask'])

    def update_target(self, momentum: float) -> None:
        self.core.update_target(momentum)

    def set_centering(self, mean: torch.Tensor, alpha: float) -> None:
        self.core.set_centering(mean, alpha)
