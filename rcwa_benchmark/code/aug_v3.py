"""Training images for the ViT-VAE: aligned library designs, late TO iterations, edge moves, crossovers."""
import os
import numpy as np
import torch
import torch.nn.functional as F


def blur(x, s):
    r = max(1, int(round(3 * s))); g = torch.exp(-(torch.arange(-r, r + 1).float() ** 2) / (2 * s * s)); g = g / g.sum()
    t = F.conv2d(F.pad(x[None, None], (r, r, 0, 0), mode="circular"), g.view(1, 1, 1, -1))
    return F.conv2d(F.pad(t, (0, 0, r, r), mode="circular"), g.view(1, 1, -1, 1))[0, 0]


def best_shift(a, ref):
    """(sx, sy) with sy in {0, ny/2} that brings a (nx, ny) closest to ref; both keep the y-mirror symmetry."""
    best = (1e9, 0, 0)
    for sy in (0, a.shape[1] // 2):
        b = np.roll(a, sy, 1)
        fa, fr = np.fft.rfft(b, axis=0), np.fft.rfft(ref, axis=0)
        c = np.fft.irfft(fr * np.conj(fa), n=a.shape[0], axis=0).sum(1)
        s = int(np.argmax(c)); d = float(np.abs(np.roll(b, s, 0) - ref).mean())
        if d < best[0]: best = (d, s, sy)
    return best[1], best[2]


def align(L):
    """Library designs shifted in x and by half a period in y onto a common reference; returns (designs, shifts)."""
    n = len(L["fom"])
    dens = [np.asarray(r, dtype=np.float32) for r in L["rho"]]
    order = np.argsort(-np.asarray(L["fom"])); ref = dens[int(order[0])]; sh = [(0, 0)] * n
    for it in range(2):
        for i in range(n):
            if i != int(order[0]): sh[i] = best_shift(dens[i], ref)
        al = [np.roll(np.roll(d, s[1], 1), s[0], 0) for d, s in zip(dens, sh)]
        ref = np.mean(al, 0)
    return dens, al, sh, order


def build(lib_dir, L, aug, seed, n_total, gate=None, n_late=30, log=print):
    rng = np.random.RandomState(seed); n = len(L["fom"])
    dens, al, sh, order = align(L)
    bin_ = [(a >= 0.5).astype(np.float32) for a in al]; iu = np.triu_indices(n, 1)
    d0 = np.array([[np.abs((dens[i] >= .5).astype(np.float32) - (dens[j] >= .5)).mean() for j in range(n)] for i in range(n)])[iu].mean()
    d1 = np.array([[np.abs(bin_[i] - bin_[j]).mean() for j in range(n)] for i in range(n)])[iu].mean()
    log(f"[aug3] alignment: mean pairwise difference {100 * d0:.0f} % -> {100 * d1:.0f} % of the pixels")
    base = [torch.tensor(a) for a in al]; orig = [(b >= 0.5).float() for b in base]
    late, owner = [], []
    for r in range(n):
        st = np.load(os.path.join(lib_dir, f"run_{r:03d}.npz"))["steps"].astype(np.float32)[-n_late:]
        late += [torch.tensor(np.roll(np.roll(x, sh[r][1], 1), sh[r][0], 0)) for x in st]; owner += [r] * len(st)
    w = np.empty(n); w[order] = np.arange(n, 0, -1); w = w / w.sum()
    pool = base + late; pw = np.concatenate([w, np.array([w[o] for o in owner]) / max(n_late, 1)]); pw = pw / pw.sum()
    symz = lambda x, k: ((x + torch.flip(x, dims=(-1,))) >= (1 if k else 0.5)).float()

    def edge_move(d):
        x = blur(d, float((1.0, 1.5, 2.0)[rng.randint(3)]))
        fld = blur(torch.tensor(rng.randn(*x.shape).astype(np.float32)), 8.0); fld = fld / (fld.std() + 1e-9)
        thr = 0.5 + 0.09 * fld.clamp(-2, 2) + rng.uniform(-0.10, 0.10)
        return symz((x >= thr).float(), rng.rand() < 0.5)

    def crossover():
        i, j = rng.choice(n, 2, replace=False, p=w); nx = base[0].shape[0]
        c = rng.randint(nx); ln = rng.randint(int(0.2 * nx), int(0.6 * nx)); m = torch.zeros(nx, 1); m[(torch.arange(nx) - c) % nx < ln] = 1
        m = blur(m.repeat(1, base[0].shape[1]), 3.0)
        return symz((blur((1 - m) * base[i] + m * base[j], 1.0) >= 0.5).float(), False)

    S = list(orig) + [(x >= 0.5).float() for x in late]
    n_cross = 0
    if aug == "v3x":
        want = int(0.35 * n_total); cand = [crossover() for _ in range(2 * want)]
        if gate is not None:
            fr = gate(S); fc = gate(cand); own = np.array(list(range(n)) + owner)
            dr = np.linalg.norm(fr[:, None] - fr[None], axis=-1); dr[own[:, None] == own[None]] = np.inf
            thr = float(dr[:n].min(1).max())
            dc = np.linalg.norm(fc[:, None] - fr[None], axis=-1).min(1); keep = dc <= thr
            log(f"[aug3] ViT gate: {int(keep.sum())} of {len(cand)} crossovers kept (distance to the nearest real TO design <= {thr:.2f}; "
                f"crossovers: median {np.median(dc):.2f})")
            cand = [c for c, k in zip(cand, keep) if k]
        cand = cand[:want]; S += cand; n_cross = len(cand)
    n_edge = 0
    while len(S) < n_total:
        S.append(edge_move(pool[rng.choice(len(pool), p=pw)])); n_edge += 1
    log(f"[aug3] {aug}: {n} library designs (aligned), {len(late)} late TO iterations, {n_cross} crossovers, {n_edge} edge moves")
    return base, orig, S, {"shifts": sh, "n_late": len(late), "n_cross": n_cross, "n_edge": n_edge}
