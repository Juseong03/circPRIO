import math, numpy as np, torch, pandas as pd
from torch import nn
from types import SimpleNamespace

SET_CAP = 512  # label-blind chunk size for gene sets (training and inference)
INFER_PARTITIONS = 4  # genes above SET_CAP: scores averaged over this many seeded label-blind partitions at inference


class BiasedLayer(nn.Module):
    """Pre-LN transformer encoder layer whose attention logits take an additive float mask (padding and relation bias)."""

    def __init__(self, d=128, heads=4, ff=256, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h, bias):
        x = self.n1(h)
        h = h + self.drop(self.attn(x, x, x, attn_mask=bias, need_weights=False)[0])
        return h + self.drop(self.ff(self.n2(h)))


class SetHead(nn.Module):
    """per-row projection, two attention layers within the gene set, score head."""

    def __init__(self, d, heads=4, layers=2):
        super().__init__()
        self.heads = heads
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128))
        self.layers = nn.ModuleList([BiasedLayer(128, heads) for _ in range(layers)])
        self.out = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x, mask):
        batch, n, _ = x.shape
        bias = torch.zeros(batch, self.heads, n, n, device=x.device)
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf")).reshape(
            batch * self.heads, n, n
        )
        h = self.proj(x)
        for layer in self.layers:
            h = layer(h, bias)
        return self.out(h).squeeze(-1)


def gene_sets(ctx, genes, rng=None, partitions=1):
    """Label-blind sets: each gene's universe rows; genes above SET_CAP split into random chunks of <= SET_CAP rows.
    rng: training (new partition per call). Inference: `partitions` seeded partitions, deterministic."""
    sets = []
    for g in genes:
        rows = ctx.members[g]
        if len(rows) <= SET_CAP:
            sets.append((g, 0, rows))
            continue
        k = math.ceil(len(rows) / SET_CAP)
        for p in range(partitions if rng is None else 1):
            r = (
                rng
                if rng is not None
                else np.random.default_rng(1_000_003 * (p + 1) + int(g))
            )
            perm = r.permutation(rows)
            sets += [(g, p, np.sort(c)) for c in np.array_split(perm, k)]
    return sets


@torch.inference_mode()
def predict(context, features, heads, batch=16):
    """Score complete gene sets in canonical row order. Fold routes rows to frozen heads."""
    d = context[["candidate_id", "gene", "fold"]].reset_index(drop=True)
    if d.empty or d.isna().any().any() or not d.candidate_id.is_unique:
        raise ValueError(
            "Expected nonempty, complete context with unique candidate IDs"
        )
    if d.groupby("gene").fold.nunique().max() != 1 or set(d.fold) - heads.keys():
        raise ValueError("Each gene requires exactly one available fold")
    if features.shape != (len(d), 384) or not np.isfinite(features).all():
        raise ValueError("Expected finite aligned G, M, J features with 384 columns")
    _, g = np.unique(d.gene, return_inverse=True)
    ctx = SimpleNamespace(
        members=pd.Series(np.arange(len(d))).groupby(g).apply(np.asarray).tolist()
    )
    total = np.zeros(len(d))
    count = np.zeros(len(d), dtype=int)
    for f, head in heads.items():
        head.eval()
        sets = gene_sets(
            ctx, np.unique(g[d.fold.values == f]), partitions=INFER_PARTITIONS
        )
        for start in range(0, len(sets), batch):
            groups = sets[start : start + batch]
            n = max(len(r) for _, _, r in groups)
            x = torch.zeros(len(groups), n, 384)
            mask = torch.zeros(len(groups), n, dtype=torch.bool)
            for i, (_, _, r) in enumerate(groups):
                x[i, : len(r)] = torch.from_numpy(features[r])
                mask[i, : len(r)] = True
            scores = head(x, mask).numpy()
            for i, (_, _, r) in enumerate(groups):
                total[r] += scores[i, : len(r)]
                count[r] += 1
    if (
        not np.array_equal(
            count, np.where(np.bincount(g)[g] > SET_CAP, INFER_PARTITIONS, 1)
        )
        or not np.isfinite(total).all()
    ):
        raise RuntimeError("Invalid scores or partition coverage")
    return total / count


def ranked(context, scores):
    out = (
        context[["candidate_id", "gene", "fold"]]
        .assign(score=scores)
        .sort_values(["gene", "score", "candidate_id"], ascending=[True, False, True])
    )
    out["rank"] = out.groupby("gene").cumcount() + 1
    return out
