"""Frozen branch architectures. Supply a compatible external SpliceBERT backbone for J."""

import math
import numpy as np
import torch
from torch import nn
from .model import BiasedLayer

COV = [
    "intron_upstream",
    "intron_downstream",
    "flank_upstream",
    "flank_downstream",
    "candidate_exon_span",
    "repeat_flanks",
    "repeat_acceptor",
    "repeat_donor",
    "gc_acceptor",
    "gc_donor",
]


class GTrunk(nn.Module):
    def __init__(self, d=len(COV)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(0.3),
        )

    def forward(self, cov, **_):
        return self.net(cov)


D = 128
N_TYPES = 7  # CLS, summary x3, duplex x3
OVERLAP_SLACK = 50
FREQS = 2.0 ** np.arange(6) * np.pi


def fourier(v):
    """v (..., k) -> (..., k * 12): sin and cos at 6 frequencies."""
    a = v[..., None] * torch.as_tensor(FREQS, dtype=v.dtype, device=v.device)
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class IPETrunk(nn.Module):
    def __init__(self, heads=4, layers=2):
        super().__init__()
        self.heads = heads

        self.region = nn.Embedding(3, D)
        self.geom = nn.Sequential(nn.Linear(3 * 12 + 3, D), nn.GELU(), nn.Linear(D, D))
        self.summary = nn.Linear(5, D)
        self.ttype = nn.Embedding(N_TYPES, D)
        self.cls = nn.Parameter(torch.zeros(D))
        self.rel = nn.Parameter(torch.zeros(heads, N_TYPES, N_TYPES))
        self.overlap = nn.Parameter(torch.zeros(heads))
        self.layers = nn.ModuleList([BiasedLayer(heads=heads) for _ in range(layers)])
        self.out = nn.Sequential(
            nn.LayerNorm(2 * D), nn.Linear(2 * D, 128), nn.GELU(), nn.Dropout(0.3)
        )

    def duplex(self, feat):
        region = feat[:, 0].long()
        score, n = feat[:, 1], feat[:, 2]
        c1, c2 = (feat[:, 4] + feat[:, 5]) / 2, (feat[:, 7] + feat[:, 8]) / 2
        dist = (
            torch.stack([torch.log1p(c1), torch.log1p(c2), torch.log1p(c1 + c2)], 1)
            / 12
        )
        num = torch.stack([torch.log1p(n) / 6, score / 100, (score + n) / (2 * n)], 1)
        g = self.geom(torch.cat([fourier(dist), num], 1))
        return g + self.region(region) + self.ttype(region + 4)

    def forward(self, tok_feat, tok_index, summary):
        B, K = tok_index.shape
        dev = summary.device
        valid = tok_index >= 0
        dup = torch.zeros(B, K, D, device=dev)
        types = torch.zeros(B, K, dtype=torch.long, device=dev)
        if len(tok_feat):
            e = self.duplex(tok_feat)
            dup[valid] = e
            types[valid] = tok_feat[:, 0].long() + 4
        s = self.summary(summary) + self.ttype(torch.arange(1, 4, device=dev))[None]
        h = torch.cat(
            [(self.cls + self.ttype.weight[0]).expand(B, 1, D), s, dup], 1
        )  # (B, 4 + K, D)
        ty = torch.cat([torch.arange(4, device=dev).expand(B, 4), types], 1)
        keep = torch.cat([torch.ones(B, 4, dtype=torch.bool, device=dev), valid], 1)
        bias = self.rel[:, ty[:, :, None], ty[:, None, :]].permute(
            1, 0, 2, 3
        )  # (B, H, T, T)
        if len(tok_feat):
            side = torch.full((B, K, 2), -1.0, device=dev)
            lo, hi = torch.zeros(B, K, 2, device=dev), torch.zeros(B, K, 2, device=dev)
            side[valid] = tok_feat[:, [3, 6]]
            lo[valid], hi[valid] = tok_feat[:, [4, 7]], tok_feat[:, [5, 8]]
            ov = torch.zeros(B, K, K, dtype=torch.bool, device=dev)
            for a in range(2):
                for b in range(2):
                    same = (side[:, :, None, a] == side[:, None, :, b]) & (
                        side[:, :, None, a] >= 0
                    )
                    hit = (lo[:, :, None, a] <= hi[:, None, :, b] + OVERLAP_SLACK) & (
                        lo[:, None, :, b] <= hi[:, :, None, a] + OVERLAP_SLACK
                    )
                    ov |= same & hit
            ov &= ~torch.eye(K, dtype=torch.bool, device=dev)[None]
            bias = bias.clone()
            bias[:, :, 4:, 4:] += (
                self.overlap[None, :, None, None] * ov[:, None].float()
            )
        bias = bias.masked_fill(~keep[:, None, None, :], float("-inf")).reshape(
            B * self.heads, 4 + K, 4 + K
        )
        for layer in self.layers:
            h = layer(h, bias)
        vf = valid[..., None].float()
        pooled = (h[:, 4:] * vf).sum(1) / vf.sum(1).clamp(min=1)
        return self.out(torch.cat([h[:, 0], pooled], 1))


POOLINGS = ("mean", "max", "meanmax", "attn", "topk")


class SiteEncoder(nn.Module):
    """One splice-site window (B, L, width) -> pooled vector. Legacy name: Side."""

    def __init__(self, width=512, pool="meanmax", hidden=128, kernel=9):
        super().__init__()
        if pool not in POOLINGS:
            raise ValueError(f"pool must be one of {POOLINGS}")
        self.pool = pool
        self.project = nn.Sequential(nn.Linear(width, hidden), nn.GELU())
        self.conv = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2),
            nn.GELU(),
        )
        self.dim = 2 * hidden if pool == "meanmax" else hidden
        if pool == "attn":
            self.score = nn.Conv1d(hidden, 1, 1)

    def features(self, x):
        """Position-wise features (B, hidden, L) before pooling."""
        return self.conv(self.project(x).transpose(1, 2))

    def forward(self, x):
        h = self.features(x)
        if self.pool == "max":
            return h.amax(-1)
        if self.pool == "meanmax":
            return torch.cat([h.mean(-1), h.amax(-1)], 1)
        if self.pool == "attn":
            return (h * torch.softmax(self.score(h), -1)).sum(-1)
        if self.pool == "topk":
            return h.topk(10, -1).values.mean(-1)
        return h.mean(-1)


class JunctionTrunk(nn.Module):
    """Junction branch of circPRIO-RCM: acceptor/donor encoders -> [2 x dim] -> Linear -> 128 (GELU, dropout 0.3).

    pool='mean' is the published branch (legacy JunctionTrunk/SideCNN); pool='meanmax' the legacy CircPairTrunk variant.
    """

    def __init__(self, pool="mean", width=512):
        super().__init__()
        self.upper, self.lower = SiteEncoder(width, pool), SiteEncoder(width, pool)
        self.fc = nn.Sequential(
            nn.Linear(2 * self.upper.dim, 128), nn.GELU(), nn.Dropout(0.3)
        )

    def forward(self, acceptor, donor, **_):
        return self.fc(torch.cat([self.upper(acceptor), self.lower(donor)], 1))


CLS, EOS, BASE_ID = (
    1,
    2,
    6,
)  # multimolecule RnaTokenizer: <cls>=1, <eos>=2, A/C/G/U = 6..9 (checked in tests)


class LoraLinear(nn.Module):
    """Frozen linear layer + low-rank update B @ A (r = 8, alpha = 16); B starts at zero so training starts from the frozen model."""

    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(
            torch.randn(r, base.in_features) / math.sqrt(base.in_features)
        )
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def tokens(codes):
    """ACGT codes (B, 2, 400) -> joint token ids (B, 802): <cls> acceptor donor <eos> (as circprio.embedding joint mode)."""
    x = codes.reshape(len(codes), -1).astype(np.int64) + BASE_ID
    return np.concatenate([np.full((len(x), 1), CLS), x, np.full((len(x), 1), EOS)], 1)


LORA_INFER_CHUNK = 64


class LoraJunctionTrunk(nn.Module):
    """SpliceBERT (frozen) with LoRA on every self-attention query and value, joint 800-nt input, then the circPRIO mean trunk."""

    def __init__(self, network):
        super().__init__()
        self.bert = network.requires_grad_(False)
        for layer in self.bert.encoder.layer:
            att = layer.attention.self
            att.query, att.value = LoraLinear(att.query), LoraLinear(att.value)
        self.trunk = JunctionTrunk("mean")

    def train(self, mode=True):
        super().train(mode)
        self.bert.eval()  # frozen backbone without dropout; LoRA parameters still receive gradients
        return self

    def forward(self, ids, **_):
        # addendum 2: without gradients (circprio.training.logits passes 512 rows) score in chunks of LORA_INFER_CHUNK rows;
        # 512 x 802-token attention needs > 44 GiB. Row-wise outputs are unchanged (the trunk is in eval mode).
        if not torch.is_grad_enabled() and len(ids) > LORA_INFER_CHUNK:
            return torch.cat([self.forward(c) for c in ids.split(LORA_INFER_CHUNK)])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            h = self.bert(
                input_ids=ids, attention_mask=torch.ones_like(ids)
            ).last_hidden_state
        h = h[:, 1:-1].float()
        return self.trunk(h[:, :400], h[:, 400:])
