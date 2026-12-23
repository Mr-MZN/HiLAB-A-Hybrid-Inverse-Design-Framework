"""Topology optimization of the deflector: cone filter, tanh projection, Adam."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn.functional as F


def cone_filter_nm(rho: torch.Tensor, radius_nm: float,
                   dx_nm: float, dy_nm: float) -> torch.Tensor:
    """Cone filter with the radius given in NANOMETRES."""
    rx = max(1, min(int(round(radius_nm / dx_nm)), rho.shape[0] // 4))
    ry = max(1, min(int(round(radius_nm / dy_nm)), rho.shape[1] // 4))
    yy, xx = torch.meshgrid(
        torch.arange(-rx, rx + 1, dtype=torch.float32, device=rho.device) * dx_nm,
        torch.arange(-ry, ry + 1, dtype=torch.float32, device=rho.device) * dy_nm,
        indexing="ij")
    w = torch.clamp(radius_nm - torch.sqrt(xx ** 2 + yy ** 2), min=0.0)
    w = (w / w.sum()).view(1, 1, 2 * rx + 1, 2 * ry + 1)
    x = rho[None, None]
    x = F.pad(x, (ry, ry, rx, rx), mode="circular")
    out = F.conv2d(x, w)[0, 0]
    return 0.5 * (out + torch.flip(out, dims=(-1,)))


def tanh_project(rho: torch.Tensor, alpha: float, eta: float = 0.5) -> torch.Tensor:
    """Smoothed Heaviside projection (Wang/Lazarov/Sigmund form)."""
    a = torch.as_tensor(float(alpha), dtype=rho.dtype, device=rho.device)
    e = torch.as_tensor(float(eta), dtype=rho.dtype, device=rho.device)
    return ((torch.tanh(a * e) + torch.tanh(a * (rho - e))) /
            (torch.tanh(a * e) + torch.tanh(a * (1 - e)) + 1e-12))


def logistic_schedule(i: int, N: int, lo: float, hi: float, k: float) -> float:
    return float(lo + (hi - lo) / (1.0 + math.exp(-k * (i / max(N, 1) - 0.5))))


def partial_TO(problem, seed: int, n_iter: int = 35, lr: float = 0.05,
               r_min: float = 15.0, r_max: float = 35.0, k_cone: float = 15.0,
               a_min: float = 1.0, a_max: float = 8.0, s_alpha: float = 10.0,
               t1_mean: float = 205.0, t1_std: float = 30.0,
               t2_mean: float = 300.0, t2_std: float = 50.0,
               optimize_thickness: bool = False, save_steps: bool = True,
               verbose: bool = False) -> dict:
    """One early-terminated TO run with randomized physical parameters."""
    dev = problem.device
    g = torch.Generator(device="cpu"); g.manual_seed(int(seed))

    t1 = float(np.clip(t1_mean + t1_std * torch.randn(1, generator=g).item(),
                       *problem.t1_bounds))
    t2 = float(np.clip(t2_mean + t2_std * torch.randn(1, generator=g).item(),
                       *problem.t2_bounds))

    def logit(t, lo, hi):
        y = float(np.clip((t - lo) / (hi - lo), 1e-4, 1 - 1e-4))
        return math.log(y / (1 - y))

    u = torch.tensor([logit(t1, *problem.t1_bounds),
                      logit(t2, *problem.t2_bounds)],
                     dtype=torch.float32, device=dev,
                     requires_grad=optimize_thickness)

    rho = (0.5 + 0.1 * (2 * torch.rand(problem.nx, problem.ny, generator=g) - 1))
    rho = rho.to(dev).requires_grad_(True)

    params = [{"params": [rho], "lr": lr}]
    if optimize_thickness:
        params.append({"params": [u], "lr": 0.1})
    opt = torch.optim.Adam(params)

    dx_nm = problem.Lx / problem.nx
    dy_nm = problem.Ly / problem.ny

    def symmetrize(x):
        """Mirror symmetry in y."""
        return 0.5 * (x + torch.flip(x, dims=(-1,)))

    trace, solves = [], 0
    steps = []
    for i in range(n_iter):
        radius = logistic_schedule(i, n_iter, r_min, r_max, k_cone)
        alpha = logistic_schedule(i, n_iter, a_min, a_max, s_alpha)
        opt.zero_grad(set_to_none=True)
        rp = tanh_project(cone_filter_nm(symmetrize(rho), radius, dx_nm, dy_nm), alpha)
        FoM = problem.fom(rp, u)
        (-FoM).backward()
        opt.step()
        solves += len(problem.lams)
        with torch.no_grad():
            rho.clamp_(0, 1)
        trace.append(float(FoM.detach()))
        if save_steps:
            with torch.no_grad():
                e = problem.efficiencies(rp.detach(), u.detach())
            steps.append({"iter": i, "rho": rp.detach().cpu().clone(),
                          "fom_soft": float(FoM.detach()),
                          "eff": [float(v) for v in e],
                          "fom_min": float(e.min()),
                          "radius_nm": radius, "alpha": alpha})
            solves += len(problem.lams)
        if verbose and (i % 10 == 0 or i == n_iter - 1):
            print(f"    it {i:02d}  FoM={trace[-1]:.5f}  r={radius:.2f} a={alpha:.2f}")

    with torch.no_grad():
        radius = logistic_schedule(n_iter - 1, n_iter, r_min, r_max, k_cone)
        alpha = logistic_schedule(n_iter - 1, n_iter, a_min, a_max, s_alpha)
        final = tanh_project(cone_filter_nm(symmetrize(rho.detach()), radius,
                                            dx_nm, dy_nm), alpha)
        t1f, t2f = problem.thicknesses(u.detach())

    return {"seed": seed, "rho": final.detach(), "rho_raw": rho.detach(),
            "u": u.detach(), "t1_nm": float(t1f), "t2_nm": float(t2f),
            "trace": trace, "fom_soft": trace[-1], "rcwa_solves": solves,
            "steps": steps}


