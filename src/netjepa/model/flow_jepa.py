"""Stage 3: the fixed flow-level Net-JEPA and the same-encoder baselines (packets only: X, no S / H /
P / B, no host features anywhere).

Net-JEPA (validation 03, "Corrected minimal objectives", Level 1):
  * masks from ``netjepa.training.masking.sample_masks`` (context / target packet indices);
  * context encoder E_theta sees ONLY the visible packets: they are gathered BEFORE attention, with
    a learned position embedding at their original index, so no hidden or padded packet can reach
    it (guard ``tests/guards/test_mask_leak.py``);
  * EMA target encoder E_xi on the full clean sequence; packet targets = LayerNorm of the target
    encoder OUTPUT at the original target indices;
  * narrow predictor g_phi (64-d, 2 layers): context latents + mask tokens at the target positions;
  * one attention pool P (a learned query) gives the flow vector: u = P_theta(H) on the context,
    u_bar = P_xi(H_bar) on the target side (EMA copy of the same pool);
  * loss  L_pkt (L1 on the targets) + L_flow (1 - cos(r_phi(u), sg(u_bar))) + lambda * SIGReg(u);
    VICReg on u instead of SIGReg is the ablation (``reg='vicreg'``);
  * embedding used downstream: z(x) = P_xi(E_xi(x_full)) in eval mode.
"EMA target + SIGReg" is a hybrid, not LeJEPA (LeJEPA has no teacher; validation 01, item 13).

Baselines on the SAME encoder architecture (``FlowEncoder``):
  * MAE: the context encoder on the visible packets, a decoder of the predictor's shape that
    reconstructs the standardised raw features of the target packets (MSE); z = masked mean of the
    encoder output on the full sequence;
  * contrastive (SimCLR-style): two views = two independent visible subsets from sample_masks,
    attention pool + projection MLP, NT-Xent (temperature 0.2); z = pool(encoder(full));
  * random init: no pretraining; z = masked mean of the untrained encoder output.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gather(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """t [B, L, D], idx [B, N] -> [B, N, D]."""
    return t.gather(1, idx.unsqueeze(-1).expand(-1, -1, t.size(-1)))


def _safe_kpm(valid: torch.Tensor) -> torch.Tensor:
    """Key padding mask (True = ignore). A row with no valid entry keeps its first key so attention
    never sees an all-masked row (its outputs are padding and unconstrained)."""
    kpm = ~valid
    empty = ~valid.any(dim=1)
    if empty.any():
        kpm = kpm.clone()
        kpm[empty, 0] = False
    return kpm


def degraded_context(masks, x_ctx_mask: torch.Tensor):
    """Context packets that a degraded view dropped become invisible (positions unchanged)."""
    from netjepa.training.masking import MaskBatch
    keep = x_ctx_mask.gather(1, masks.ctx_idx)
    return MaskBatch(masks.ctx_idx, masks.ctx_valid & keep, masks.tgt_idx, masks.tgt_valid)


def masked_mean(h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    w = valid.float().unsqueeze(-1)
    return (h * w).sum(1) / w.sum(1).clamp(min=1.0)


class FlowEncoder(nn.Module):
    """Packet tokens -> latents. Takes the tokens to encode, their original positions and validity."""

    def __init__(self, n_features: int, d_model: int = 128, n_layers: int = 4, n_heads: int = 4,
                 dim_ff: int = 256, dropout: float = 0.1, max_len: int = 64):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        h = (self.inp(tokens) + self.pos(pos)) * valid.unsqueeze(-1)
        return self.norm(self.tf(h, src_key_padding_mask=_safe_kpm(valid)))

    def full(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(x.size(1), device=x.device).expand(x.size(0), -1)
        return self(x, pos, x_mask)


class AttnPool(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.att = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        out, _ = self.att(self.q.expand(h.size(0), -1, -1), h, h, key_padding_mask=_safe_kpm(valid),
                          need_weights=False)
        return self.norm(out[:, 0])


class Predictor(nn.Module):
    """Narrow predictor / decoder: context latents + mask tokens at target positions -> outputs."""

    def __init__(self, d_model: int = 128, out_dim: int = 128, dim: int = 64, n_layers: int = 2,
                 n_heads: int = 4, max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(d_model, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(dim, n_heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, out_dim))
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, ctx_h, ctx_idx, ctx_valid, tgt_idx, tgt_valid) -> torch.Tensor:
        c = (self.inp(ctx_h) + self.pos(ctx_idx)) * ctx_valid.unsqueeze(-1)
        t = (self.mask_token + self.pos(tgt_idx)) * tgt_valid.unsqueeze(-1)
        h = torch.cat([c, t], dim=1)
        valid = torch.cat([ctx_valid, tgt_valid], dim=1)
        h = self.tf(h, src_key_padding_mask=_safe_kpm(valid))
        return self.out(h[:, ctx_h.size(1):])


def sigreg(u: torch.Tensor, n_slices: int = 512, t_max: float = 5.0, n_t: int = 17) -> torch.Tensor:
    """Epps-Pulley test of every random 1-D projection of the batch against N(0, 1): weighted
    squared distance between the empirical and the standard-normal characteristic function,
    integrated over t in [-t_max, t_max], scaled by the batch size, averaged over slices."""
    a = torch.randn(u.size(1), n_slices, device=u.device, dtype=u.dtype)
    a = a / a.norm(dim=0, keepdim=True)
    s = u @ a                                                        # [B, S]
    t = torch.linspace(-t_max, t_max, n_t, device=u.device, dtype=u.dtype)
    st = s.unsqueeze(-1) * t                                         # [B, S, T]
    phi = torch.exp(-0.5 * t ** 2)
    err = (st.cos().mean(0) - phi) ** 2 + st.sin().mean(0) ** 2      # [S, T]
    return torch.trapezoid(err * phi, t, dim=-1).mean() * u.size(0)


def vicreg_reg(u: torch.Tensor) -> torch.Tensor:
    """VICReg variance + covariance terms on u (the ablation of SIGReg)."""
    u = u - u.mean(0)
    std = torch.sqrt(u.var(0) + 1e-4)
    cov = (u.T @ u) / max(u.size(0) - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).mean() + off.pow(2).sum() / u.size(1)


class FlowJEPA(nn.Module):
    def __init__(self, n_features: int = 13, d_model: int = 128, n_layers: int = 4, n_heads: int = 4,
                 dim_ff: int = 256, dropout: float = 0.1, pred_dim: int = 64, pred_layers: int = 2,
                 max_len: int = 64, reg: str = 'sigreg', lam: float = 0.05):
        super().__init__()
        self.encoder = FlowEncoder(n_features, d_model, n_layers, n_heads, dim_ff, dropout, max_len)
        self.pool = AttnPool(d_model, n_heads)
        self.predictor = Predictor(d_model, d_model, pred_dim, pred_layers, n_heads, max_len, dropout)
        self.proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_pool = copy.deepcopy(self.pool)
        for p in list(self.target_encoder.parameters()) + list(self.target_pool.parameters()):
            p.requires_grad_(False)
        self.reg, self.lam = reg, lam

    # --- the interfaces pinned by the guards ---------------------------------------------------
    def context_latents(self, x, x_mask, masks) -> torch.Tensor:
        """[B, Nc, D]: the context encoder on the visible packets only."""
        return self.encoder(_gather(x, masks.ctx_idx), masks.ctx_idx, masks.ctx_valid)

    def predict(self, x, x_mask, masks, ctx_h: torch.Tensor | None = None) -> torch.Tensor:
        """[B, Nt, D]: predicted target-encoder outputs at the target positions."""
        if ctx_h is None:
            ctx_h = self.context_latents(x, x_mask, masks)
        return self.predictor(ctx_h, masks.ctx_idx, masks.ctx_valid, masks.tgt_idx, masks.tgt_valid)

    # --- training -----------------------------------------------------------------------------
    @torch.no_grad()
    def targets(self, x, x_mask):
        h = self.target_encoder.full(x, x_mask)
        return h, self.target_pool(h, x_mask)

    def loss(self, x, x_mask, masks, x_ctx=None, x_ctx_mask=None) -> dict:
        """``x_ctx`` / ``x_ctx_mask``: an optional degraded copy of x for the CONTEXT side only
        (same packet positions); the targets always come from the clean x."""
        if x_ctx is not None:
            masks = degraded_context(masks, x_ctx_mask)
        xc = x if x_ctx is None else x_ctx
        ctx_h = self.context_latents(xc, x_mask, masks)
        pred = self.predict(xc, x_mask, masks, ctx_h)
        h_bar, u_bar = self.targets(x, x_mask)
        y = F.layer_norm(_gather(h_bar, masks.tgt_idx), (h_bar.size(-1),))
        tv = masks.tgt_valid.float()
        per = ((pred - y).abs().mean(-1) * tv).sum(1) / tv.sum(1).clamp(min=1)
        has = masks.tgt_valid.any(1)
        l_pkt = per[has].mean() if has.any() else pred.sum() * 0
        u = self.pool(ctx_h, masks.ctx_valid)
        l_flow = (1 - F.cosine_similarity(self.proj(u), u_bar.detach(), dim=-1)).mean()
        r = sigreg(u) if self.reg == 'sigreg' else vicreg_reg(u)
        return {'loss': l_pkt + l_flow + self.lam * r, 'l_pkt': l_pkt, 'l_flow': l_flow, 'reg': r}

    @torch.no_grad()
    def update_target(self, m: float) -> None:
        for src, dst in ((self.encoder, self.target_encoder), (self.pool, self.target_pool)):
            for p, q in zip(src.parameters(), dst.parameters()):
                q.mul_(m).add_(p.detach(), alpha=1 - m)

    # --- downstream ---------------------------------------------------------------------------
    @torch.no_grad()
    def embed(self, x, x_mask) -> torch.Tensor:
        return self.target_pool(self.target_encoder.full(x, x_mask), x_mask)

    def backbone(self):
        """(encoder, pool) used for fine-tuning: the EMA target side, as z."""
        return copy.deepcopy(self.target_encoder), copy.deepcopy(self.target_pool)


class FlowMAE(nn.Module):
    def __init__(self, n_features: int = 13, d_model: int = 128, n_layers: int = 4, n_heads: int = 4,
                 dim_ff: int = 256, dropout: float = 0.1, pred_dim: int = 64, pred_layers: int = 2,
                 max_len: int = 64):
        super().__init__()
        self.encoder = FlowEncoder(n_features, d_model, n_layers, n_heads, dim_ff, dropout, max_len)
        self.decoder = Predictor(d_model, n_features, pred_dim, pred_layers, n_heads, max_len, dropout)

    def loss(self, x, x_mask, masks, x_ctx=None, x_ctx_mask=None) -> dict:
        """``x_ctx`` / ``x_ctx_mask``: optional degraded context view; reconstruction targets clean."""
        if x_ctx is not None:
            masks = degraded_context(masks, x_ctx_mask)
        xc = x if x_ctx is None else x_ctx
        ctx_h = self.encoder(_gather(xc, masks.ctx_idx), masks.ctx_idx, masks.ctx_valid)
        rec = self.decoder(ctx_h, masks.ctx_idx, masks.ctx_valid, masks.tgt_idx, masks.tgt_valid)
        y = _gather(x, masks.tgt_idx)
        tv = masks.tgt_valid.float()
        per = (((rec - y) ** 2).mean(-1) * tv).sum(1) / tv.sum(1).clamp(min=1)
        has = masks.tgt_valid.any(1)
        l = per[has].mean() if has.any() else rec.sum() * 0
        return {'loss': l}

    @torch.no_grad()
    def embed(self, x, x_mask):
        return masked_mean(self.encoder.full(x, x_mask), x_mask)

    def backbone(self):
        return copy.deepcopy(self.encoder), AttnPool(self.encoder.norm.normalized_shape[0])


class FlowContrastive(nn.Module):
    def __init__(self, n_features: int = 13, d_model: int = 128, n_layers: int = 4, n_heads: int = 4,
                 dim_ff: int = 256, dropout: float = 0.1, max_len: int = 64, temperature: float = 0.2):
        super().__init__()
        self.encoder = FlowEncoder(n_features, d_model, n_layers, n_heads, dim_ff, dropout, max_len)
        self.pool = AttnPool(d_model, n_heads)
        self.proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.t = temperature

    def view(self, x, masks):
        return self.proj(self.pool(self.encoder(_gather(x, masks.ctx_idx), masks.ctx_idx, masks.ctx_valid),
                                   masks.ctx_valid))

    def loss(self, x, x_mask, masks, masks2) -> dict:
        a, b = F.normalize(self.view(x, masks), dim=-1), F.normalize(self.view(x, masks2), dim=-1)
        z = torch.cat([a, b])
        sim = z @ z.T / self.t
        sim.fill_diagonal_(-math.inf)
        n = a.size(0)
        tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(x.device)
        return {'loss': F.cross_entropy(sim, tgt)}

    @torch.no_grad()
    def embed(self, x, x_mask):
        return self.pool(self.encoder.full(x, x_mask), x_mask)

    def backbone(self):
        return copy.deepcopy(self.encoder), copy.deepcopy(self.pool)


class FlowRandom(nn.Module):
    """Random init (no pretraining): the same encoder, untrained."""

    def __init__(self, n_features: int = 13, d_model: int = 128, n_layers: int = 4, n_heads: int = 4,
                 dim_ff: int = 256, dropout: float = 0.1, max_len: int = 64):
        super().__init__()
        self.encoder = FlowEncoder(n_features, d_model, n_layers, n_heads, dim_ff, dropout, max_len)

    @torch.no_grad()
    def embed(self, x, x_mask):
        return masked_mean(self.encoder.full(x, x_mask), x_mask)

    def backbone(self):
        return copy.deepcopy(self.encoder), AttnPool(self.encoder.norm.normalized_shape[0])


class FlowClassifier(nn.Module):
    """Fine-tuning head: encoder + attention pool + linear layer."""

    def __init__(self, encoder: FlowEncoder, pool: AttnPool, n_classes: int):
        super().__init__()
        self.encoder, self.pool = encoder, pool
        for p in list(encoder.parameters()) + list(pool.parameters()):
            p.requires_grad_(True)
        self.head = nn.Linear(pool.norm.normalized_shape[0], n_classes)

    def features(self, x, x_mask):
        return self.pool(self.encoder.full(x, x_mask), x_mask)

    def forward(self, x, x_mask):
        return self.head(self.features(x, x_mask))
