"""Shared settings and helpers of the HiLAB deflector study (RCWA)."""
import os, sys, math, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(os.path.dirname(HERE)))  # repository root, for src.model
import numpy as np
import torch
import torch.nn.functional as F

LY_MEAN, LY_STD = 700.0, 100.0  # y period, nm
T1_MEAN, T1_STD = 205.0, 30.0  # TiO2 thickness, nm
T2_MEAN, T2_STD = 300.0, 50.0  # SiO2 thickness, nm
N_RUNS, N_ITER = 30, 35
R_MIN_NM, R_MAX_NM = 25.0, 62.5  # cone filter radius, nm
A_MIN, A_MAX = 1.0, 8.0  # tanh projection steepness
LATENT = 8
KL_W, BIN_W = 0.02, 0.1
AUG_N = 4000
N_BO = 350
LY_BOUNDS = (400.0, 1000.0)
T1_BOUNDS = (150.0, 300.0)
T2_BOUNDS = (100.0, 450.0)
NX, NY = 256, 128  # design grid
SEARCH_TRUNC_CAP, SEARCH_TY = 32, 4
SCORE_TRUNC, SCORE_TY = 128, 4  # reporting level
SEARCH_LEVEL = "96up"  # level of the latent search and the fine-tune


def outdir(stack):
    d = os.path.join(HERE, "out", stack); os.makedirs(d, exist_ok=True); return d


def make_problem(stack="alt", score=False):
    from hilab_physics import HiLABDeflector
    p = HiLABDeflector(lam_nm=(470.0, 550.0, 660.0), orders=(7, 6, 5), ly_nm=LY_MEAN, nx=NX, ny=NY,
                       t1_bounds=T1_BOUNDS, t2_bounds=T2_BOUNDS, order_cap=SEARCH_TRUNC_CAP, stack=stack)
    p.use_sym = True
    p.ty = SEARCH_TY
    if score:
        p.trunc, p.ty = [SCORE_TRUNC] * 3, SCORE_TY
    return p


def logit(t, lo, hi):
    y = float(np.clip((t - lo) / (hi - lo), 1e-4, 1 - 1e-4)); return math.log(y / (1 - y))


def u_of(p, t1, t2):
    return torch.tensor([logit(t1, *p.t1_bounds), logit(t2, *p.t2_bounds)], dtype=torch.float32, device=p.device)


def sym(x):
    return 0.5 * (x + torch.flip(x, dims=(-1,)))


@torch.no_grad()
def eval_binary(p, rho_bin, ly, t1, t2):
    """Efficiencies (470, 550, 660) of a binary y-symmetric pattern at the search truncation."""
    p.set_ly(ly)
    e = p.efficiencies(sym(rho_bin.to(p.device).float()), u_of(p, t1, t2))
    return [float(v) for v in e]


LEVELS = {
    "32":     ([32, 29, 24], 4, None),
    "32up":   ([32, 29, 24], 4, (8, 4)),
    "48up":   ([48, 48, 48], 4, (8, 4)),
    "64up":   ([64, 64, 64], 4, (8, 4)),
    "96up":   ([96, 96, 96], 4, (8, 4)),
    "128up":  ([128, 128, 128], 4, (8, 4)),
}


def out2(stack):
    return outdir(stack + "_v2")


@torch.no_grad()
def eval_at(p, rho_bin, ly, t1, t2, level):
    """Efficiencies (470, 550, 660) of a binary pattern at one truncation level, batched symmetric solver."""
    from rcwa_sym_batch import efficiencies_batch
    tr, ty, up = LEVELS[level]
    p.set_ly(ly); p.trunc, p.ty, p.upsample = list(tr), ty, up
    r = sym(rho_bin.to(p.device).float())[None]
    e = efficiencies_batch(p, r, u_of(p, t1, t2)[None])[0]
    torch.cuda.empty_cache()
    return [float(v) for v in e]


def postprocess(img, sigma, thr):
    """Decoder image (128, 256) -> binary y-symmetric design (256, 128)"""
    t = img
    if sigma > 0:
        r = int(round(3 * sigma)); g = torch.exp(-(torch.arange(-r, r + 1, device=img.device).float() ** 2) / (2 * sigma * sigma)); g = g / g.sum()
        t = F.conv2d(F.pad(t[None, None], (r, r, 0, 0), mode="circular"), g.view(1, 1, 1, -1))
        t = F.conv2d(F.pad(t, (0, 0, r, r), mode="circular"), g.view(1, 1, -1, 1))[0, 0]
    return (sym(t.T.contiguous()) >= thr).float()
