"""Batched version of the symmetric RCWA solver."""
import math
import torch
from rcwa_sym import SymBasis, _Sim, PI


class EigB(torch.autograd.Function):
    """Batched complex eigendecomposition with torcwa's stabilised (Lorentzian-broadened) backward, written for a leading batch dimension."""
    broadening = 1e-10
    on_cpu = False

    @staticmethod
    def forward(ctx, x):
        if EigB.on_cpu and x.is_cuda:
            lam, vec = torch.linalg.eig(x.detach().cpu())
            lam, vec = lam.to(x.device), vec.to(x.device)
        else:
            lam, vec = torch.linalg.eig(x)
        ctx.save_for_backward(lam, vec)
        ctx.real_in = not torch.is_complex(x)
        return lam, vec

    @staticmethod
    def backward(ctx, g_lam, g_vec):
        lam, vec = ctx.saved_tensors
        n = lam.shape[-1]
        if g_lam is None:
            g_lam = torch.zeros_like(lam)
        if g_vec is None:
            g_vec = torch.zeros_like(vec)
        s = lam.unsqueeze(-2) - lam.unsqueeze(-1)
        Fm = torch.conj(s) / (torch.abs(s) ** 2 + EigB.broadening)
        Fm = Fm * (1 - torch.eye(n, dtype=Fm.dtype, device=Fm.device))
        XH = torch.conj(vec).transpose(-2, -1)
        tmp = torch.conj(Fm) * (XH @ g_vec)
        grad = torch.linalg.solve(XH, torch.diag_embed(g_lam) + tmp) @ XH
        return torch.real(grad) if ctx.real_in else grad


def _batch_eps_blocks(eh, B, n_x, n_y):
    """eh"""
    def g(pa, qa, pb, qb):
        return eh[:, (pa[:, None] - pb[None, :]) % n_x, (qa[:, None] - qb[None, :]) % n_y]
    pe, qe, po, qo, w = B.pe, B.qe, B.po, B.qo, B.we
    Eee = (g(pe, qe, pe, qe) + g(pe, qe, pe, -qe) + g(pe, -qe, pe, qe) + g(pe, -qe, pe, -qe))
    Eee = Eee * (w[:, None] * w[None, :]).to(Eee.dtype)
    Eoo = 0.5 * (g(po, qo, po, qo) - g(po, qo, po, -qo) - g(po, -qo, po, qo) + g(po, -qo, po, -qo))
    return Eee, Eoo


class SimB(_Sim):
    """One wavelength, sector A, a batch of designs."""

    def __init__(self, lam, B, Gx, Gy, dtype, device, kx_inc=0.0):
        super().__init__(lam, B, Gx, Gy, dtype, device, kx_inc=kx_inc)
        Ne, No = B.Ne, B.No
        ar = torch.arange(No, device=device)
        Q11 = torch.zeros(No, Ne, dtype=dtype, device=device); Q11[ar, B.o2e] = -self.kx_o * self.ky_o
        Q22 = torch.zeros(Ne, No, dtype=dtype, device=device); Q22[B.o2e, ar] = self.ky_o * self.kx_o
        KyKy = torch.zeros(Ne, Ne, dtype=dtype, device=device); KyKy[B.o2e, B.o2e] = self.ky_o ** 2
        self.Q11, self.Q22, self.KyKy = Q11, Q22, KyKy
        self.Kx2o = torch.diag(self.kx_o ** 2)
        self.Vf_inv = torch.linalg.inv(self.Vf)
        self.half = {}

    def layer(self, d, eh, n_x, n_y):
        B = self.B; Ne, No, N = B.Ne, B.No, B.N
        b = eh.shape[0]
        Eee, Eoo = _batch_eps_blocks(eh, B, n_x, n_y)
        Einv = torch.linalg.inv(Eee)
        KxE = self.kx_e[None, :, None] * Einv
        KyE = self.ky_o[None, :, None] * Einv[:, B.o2e, :]
        Ie = torch.eye(Ne, dtype=self.dtype, device=self.device)
        Io = torch.eye(No, dtype=self.dtype, device=self.device)
        P = torch.cat((torch.cat((KxE[:, :, B.o2e] * self.ky_o[None, None, :], Ie - KxE * self.kx_e[None, None, :]), 2),
                       torch.cat((-Io + KyE[:, :, B.o2e] * self.ky_o[None, None, :], -KyE * self.kx_e[None, None, :]), 2)), 1)
        Q = torch.cat((torch.cat((self.Q11.expand(b, No, Ne), -Eoo + self.Kx2o), 2),
                       torch.cat((Eee - self.KyKy, self.Q22.expand(b, Ne, No)), 2)), 1)
        kz2, W = EigB.apply(P @ Q)
        kz = torch.sqrt(kz2)
        kz = torch.where(torch.imag(kz) < 0, -kz, kz)
        phase = torch.exp(1j * self.omega * kz * d.to(kz.dtype)[:, None])
        Hm = torch.linalg.solve(P, W * kz[:, None, :])
        VfH = self.Vf_inv @ Hm
        Wp, Mp = W * phase[:, None, :], (W - VfH) * phase[:, None, :]
        Ct = torch.cat((torch.cat((W + VfH, Mp), 2), torch.cat((Mp, W + VfH), 2)), 1)
        Ci = torch.linalg.inv(Ct)
        Cf, Cb = 2 * Ci[:, :, :N], 2 * Ci[:, :, N:]
        I = torch.eye(N, dtype=self.dtype, device=self.device)
        return [Wp @ Cf[:, :N] + W @ Cf[:, N:], W @ Cf[:, :N] + Wp @ Cf[:, N:] - I,
                Wp @ Cb[:, :N] + W @ Cb[:, N:] - I, W @ Cb[:, :N] + Wp @ Cb[:, N:]]

    def t_xx_batch(self, layers, eps_in, eps_out, m):
        N = self.B.N
        S = layers[0]
        for L in layers[1:]:
            S = self._rs(S, L, N, self.dtype, self.device)
        for side, e in (("in", eps_in), ("out", eps_out)):
            if side not in self.half:
                self.half[side] = self._halfspace(e, side)
        S = self._rs(self.half["in"], S, N, self.dtype, self.device)
        S = self._rs(S, self.half["out"], N, self.dtype, self.device)
        io, ir = self.B.index_e(m, 0), self.B.index_e(0, 0)
        kxm, kx0 = torch.real(self.kx_e[io]), torch.real(self.kx_e[ir])

        def kzr(epsmu, kx):
            k = torch.sqrt(torch.as_tensor(epsmu, dtype=self.dtype) - kx ** 2)
            return torch.where(torch.abs(torch.real(k) / torch.imag(k)) < 1e-3, torch.zeros_like(torch.real(k)),
                               torch.real(k))
        kzo, kzi = kzr(eps_out, kxm), kzr(eps_in, kx0)
        norm = torch.sqrt((1 + (kxm / kzo) ** 2) / (1 + (kx0 / kzi) ** 2)) * torch.sqrt(kzo / kzi)
        t = S[0][:, io, ir] * norm
        return torch.where(torch.isfinite(torch.abs(t)), t, torch.zeros_like(t))


_CACHE = {}


def efficiencies_batch(prob, rhos, us):
    """rhos"""
    rhos = rhos.clamp(0, 1)
    rhos = 0.5 * (rhos + torch.flip(rhos, dims=(-1,)))
    up = getattr(prob, "upsample", None)
    if up == "auto":
        up = (8, 4) if max(int(t) for t in prob.trunc) > 64 else None
    if up and (up[0] > 1 or up[1] > 1):
        rhos = rhos.repeat_interleave(int(up[0]), dim=1).repeat_interleave(int(up[1]), dim=2)
    b, n_x, n_y = rhos.shape
    ty = getattr(prob, "ty", 2)
    dev, dt = prob.device, prob.sim_dtype
    t1, t2 = prob.thicknesses(us.T)
    qy = torch.fft.fftfreq(n_y, d=1.0 / n_y, device=dev)
    shift = torch.exp(1j * PI * qy * (n_y - 1) / n_y).to(dt)[None, None, :]
    out = []
    for i in range(len(prob.lams)):
        kinc = float(getattr(prob, "inc_kx", [0.0] * len(prob.lams))[i])
        key = (i, int(prob.trunc[i]), int(ty), str(dt), str(dev), float(prob.lams[i]), kinc, float(prob.Ly))
        for k_ in [k_ for k_ in _CACHE if k_[-1] != float(prob.Ly)]: del _CACHE[k_]
        if key not in _CACHE:
            _CACHE[key] = SimB(float(prob.lams[i]), SymBasis(int(prob.trunc[i]), int(ty), dev),
                               prob.Lx, prob.Ly, dt, dev, kx_inc=kinc)
        sim = _CACHE[key]
        layers = []
        for d, mat in (((t1, prob.tio2[i]), (t2, prob.sio2[i])) if getattr(prob, "stack", "alt") == "paper" else ((t2, prob.sio2[i]), (t1, prob.tio2[i]))):
            eps = rhos.to(dt) * mat + (1 - rhos.to(dt)) * prob.air
            eh = torch.fft.fft2(eps) / (n_x * n_y) * shift
            layers.append(sim.layer(d, eh, n_x, n_y))
        out.append(torch.clamp(torch.abs(sim.t_xx_batch(layers, prob.sio2[i], prob.air, prob.orders_m[i])) ** 2, 0, 1))
    return torch.stack(out, 1)


