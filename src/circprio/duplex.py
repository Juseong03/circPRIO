"""Intronic duplex search for transcript-oriented flanks, encoded by encode()."""

import numpy as np
import numba

K, XDROP, SMIN, MAXOCC, CAP = 11, 10, 30, 200, 100_000
CODE = np.full(256, 4, np.uint8)
for i, b in enumerate(b"ACGT"):
    CODE[b] = i
    CODE[b + 32] = i


def encode(s):
    return CODE[np.frombuffer(s.encode(), np.uint8)]


@numba.njit(cache=True)
def rc_codes(x):
    out = np.empty_like(x)
    n = len(x)
    for i in range(n):
        out[n - 1 - i] = 4 if x[i] == 4 else 3 - x[i]
    return out


@numba.njit(cache=True)
def words(x):
    """K-mer code per start position (-1: contains N or low complexity)."""
    n = len(x)
    out = np.full(max(n - K + 1, 0), -1, np.int64)
    for i in range(n - K + 1):
        c = 0
        ok = True
        seen = np.zeros(64, np.bool_)
        distinct = 0
        for t in range(K):
            v = x[i + t]
            if v == 4:
                ok = False
                break
            c = c * 4 + v
            if t >= 2:
                w = x[i + t - 2] * 16 + x[i + t - 1] * 4 + v
                if not seen[w]:
                    seen[w] = True
                    distinct += 1
        if ok and distinct > 3:
            out[i] = c
    return out


@numba.njit(cache=True)
def segments(q, t, same):
    """Ungapped local alignments of q against t (t = reverse complement of the partner). Returns rows (qa, qb, ta, tb, score)."""
    wq, wt = words(q), words(t)
    order = np.argsort(wt)
    st = wt[order]
    first = np.searchsorted(st, 0)
    nq, nt = len(q), len(t)
    covered = np.zeros(nq + nt + 1, np.int64)
    res = []
    for i in range(len(wq)):
        c = wq[i]
        if c < 0:
            continue
        lo = np.searchsorted(st[first:], c) + first
        hi = np.searchsorted(st[first:], c, "right") + first
        if hi - lo > MAXOCC:
            continue
        for m in range(lo, hi):
            j = order[m]
            d = i - j + nt
            if covered[d] > i:
                continue
            # extend right from the seed end
            s = K
            best, bi = K, i + K
            a, b = i + K, j + K
            while a < nq and b < nt:
                s += 1 if (q[a] == t[b] and q[a] != 4) else -1
                a += 1
                b += 1
                if s > best:
                    best, bi = s, a
                elif best - s > XDROP:
                    break
            # extend left from the seed start
            s = best
            top, bl = best, i
            a, b = i - 1, j - 1
            while a >= 0 and b >= 0:
                s += 1 if (q[a] == t[b] and q[a] != 4) else -1
                if s > top:
                    top, bl = s, a
                elif top - s > XDROP:
                    break
                a -= 1
                b -= 1
            covered[d] = bi
            if top >= SMIN:
                qa, qb = bl, bi
                ta, tb = bl - i + j, bi - i + j
                if (
                    same and qb > nt - tb
                ):  # partner segment = [nt - tb, nt - ta) of the same sequence; keep each pair once
                    continue
                res.append((qa, qb, ta, tb, top))
    out = np.empty((len(res), 5), np.int64)
    for r in range(len(res)):
        for c in range(5):
            out[r, c] = res[r][c]
    return out


QUOTA = (16, 8, 8)
KTOK = sum(QUOTA)
LMAX = 128
STRONG = 60
BODY_HALF = 50_000
KMER = 4
FEAT = ["region", "score", "length", "side1", "lo1", "hi1", "side2", "lo2", "hi2"]
SUMMARY = ["log_n", "log_total", "max_score", "log_nearest", "has_strong"]


def pick(score, near, quota):
    """Indices kept for one region: half by score (desc), half by proximity (asc), then filled by score; at most quota."""
    if len(score) <= quota:
        return np.argsort(-score, kind="stable")
    by_score = np.argsort(-score, kind="stable")
    by_near = np.lexsort((-score, near))
    keep = list(
        dict.fromkeys(
            list(by_score[: quota // 2]) + list(by_near[: quota - quota // 2])
        )
    )
    for i in by_score:
        if len(keep) >= quota:
            break
        if i not in keep:
            keep.append(i)
    return np.array(keep[:quota])


def duplexes(u, d):
    """Tokens (n, len(FEAT)) int64, and region summaries (3, 5) for oriented introns u, d."""
    u, d = u[-CAP:], d[:CAP]
    nu = len(u)
    feats, summ = [], np.zeros((3, len(SUMMARY)), np.float32)
    for region, (q, t, same) in enumerate(
        ((u, rc_codes(d), False), (u, rc_codes(u), True), (d, rc_codes(d), True))
    ):
        seg = segments(q, t, same)
        if len(seg) == 0:
            continue
        nt = len(t)
        # arm 1 = q[qa:qb]; arm 2 = partner[nt - tb : nt - ta] in the partner's forward coordinates
        p_lo, p_hi = nt - seg[:, 3], nt - seg[:, 2]
        if region == 0:
            s1, lo1, hi1 = 0, nu - seg[:, 1], nu - seg[:, 0]
            s2, lo2, hi2 = 1, p_lo, p_hi
            near = (lo1 + hi1) // 2 + (lo2 + hi2) // 2
        elif region == 1:
            s1 = s2 = 0
            lo1, hi1, lo2, hi2 = nu - seg[:, 1], nu - seg[:, 0], nu - p_hi, nu - p_lo
            near = np.minimum((lo1 + hi1) // 2, (lo2 + hi2) // 2)
        else:
            s1 = s2 = 1
            lo1, hi1, lo2, hi2 = seg[:, 0], seg[:, 1], p_lo, p_hi
            near = np.minimum((lo1 + hi1) // 2, (lo2 + hi2) // 2)
        score = seg[:, 4]
        strong = score >= STRONG
        summ[region] = [
            np.log1p(len(seg)),
            np.log1p(score.sum()),
            score.max() / 100,
            np.log1p(near[strong].min()) if strong.any() else 0.0,
            float(strong.any()),
        ]
        for i in pick(score, near, QUOTA[region]):
            n = int(seg[i, 1] - seg[i, 0])
            feats.append([region, score[i], n, s1, lo1[i], hi1[i], s2, lo2[i], hi2[i]])
    return np.array(feats, np.int64).reshape(-1, len(FEAT)), summ
