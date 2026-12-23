"""RCWA with y-mirror symmetry (reduced Fourier basis)."""
import math
import torch
from torcwa.torch_eig import Eig

PI = 3.141592652589793


class SymBasis:
    """Index bookkeeping for one truncation (ox, oy)."""

    def __init__(self, ox, oy, device):
        P = 2 * ox + 1
        self.ox, self.oy, self.P = ox, oy, P
        p = torch.arange(-ox, ox + 1, device=device)
        qe = torch.arange(0, oy + 1, device=device)
        qo = torch.arange(1, oy + 1, device=device)
        self.pe = p.repeat_interleave(oy + 1); self.qe = qe.repeat(P)
        self.po = p.repeat_interleave(oy); self.qo = qo.repeat(P)
        self.Ne, self.No = len(self.pe), len(self.po)
        self.N = self.Ne + self.No
        self.o2e = (self.po + ox) * (oy + 1) + self.qo
        r2 = 1 / math.sqrt(2)
        self.we = torch.where(self.qe == 0, torch.full_like(self.qe, 0, dtype=torch.float32) + 0.5,
                              torch.full_like(self.qe, 0, dtype=torch.float32) + r2)
        self.wo = torch.full((self.No,), r2, device=device)

    def index_e(self, p, q=0):
        return (p + self.ox) * (self.oy + 1) + q


def _eps_blocks(eps_hat, B, n_x, n_y):
    """Even/odd blocks of the convolution matrix from the (centred) 2-D Fourier coefficients eps_hat[kx, ky] (fft layout"""
    def gather(pa, qa, pb, qb):
        return eps_hat[(pa[:, None] - pb[None, :]) % n_x, (qa[:, None] - qb[None, :]) % n_y]
    pe, qe, po, qo = B.pe, B.qe, B.po, B.qo
    w = B.we
    Eee = (gather(pe, qe, pe, qe) + gather(pe, qe, pe, -qe) + gather(pe, -qe, pe, qe) + gather(pe, -qe, pe, -qe))
    Eee = Eee * (w[:, None] * w[None, :]).to(Eee.dtype)
    Eoo = 0.5 * (gather(po, qo, po, qo) - gather(po, qo, po, -qo) - gather(po, -qo, po, qo) + gather(po, -qo, po, -qo))
    return Eee, Eoo


def _inv(A):
    return torch.linalg.inv(A)


class _Sim:
    """One wavelength, sector A only; mirrors torcwa.rcwa (Vf free-space reference)."""

    def __init__(self, lam, B, Gx, Gy, dtype, device, kx_inc=0.0):
        """kx_inc"""
        self.B, self.dtype, self.device = B, dtype, device
        self.omega = 2 * PI / lam
        f = 1.0 / lam
        kx = (torch.arange(-B.ox, B.ox + 1, device=device) * (1 / (Gx * f)) + float(kx_inc)).to(dtype)
        ky = (torch.arange(0, B.oy + 1, device=device) * (1 / (Gy * f))).to(dtype)
        self.kx_e, self.ky_e = kx[B.pe + B.ox], ky[B.qe]
        self.kx_o, self.ky_o = kx[B.po + B.ox], ky[B.qo]
        self.Kx_e = torch.diag(self.kx_e); self.Kx_o = torch.diag(self.kx_o)
        Kyoe = torch.zeros(B.No, B.Ne, dtype=dtype, device=device)
        Kyoe[torch.arange(B.No, device=device), B.o2e] = self.ky_o
        self.Ky_oe = Kyoe; self.Ky_eo = Kyoe.T.contiguous()
        self.Vf = self._V(1.0)
        self.layers = []

    def _kz(self, epsmu, kx, ky):
        kz = torch.sqrt(epsmu - kx ** 2 - ky ** 2)
        return torch.where(torch.imag(kz) < 0, torch.conj(kz), kz)

    def _V(self, epsmu):
        """E->H matrix of a homogeneous medium (torcwa's Vf/Vi/Vo), sector A."""
        B = self.B
        kze, kzo = self._kz(epsmu, self.kx_e, self.ky_e), self._kz(epsmu, self.kx_o, self.ky_o)
        a_o = -self.kx_o * self.ky_o / kzo
        d_o = self.kx_o * self.ky_o / kzo
        V = torch.zeros(B.N, B.N, dtype=self.dtype, device=self.device)
        No, Ne = B.No, B.Ne
        ar = torch.arange(No, device=self.device)
        V[ar, B.o2e] = a_o
        V[ar, Ne + ar] = -kzo - self.ky_o ** 2 / kzo
        V[No + torch.arange(Ne, device=self.device), torch.arange(Ne, device=self.device)] = kze + self.kx_e ** 2 / kze
        V[No + B.o2e, Ne + ar] = d_o
        return V

    def add_layer(self, thickness, eps_hat, n_x, n_y):
        B = self.B
        Eee, Eoo = _eps_blocks(eps_hat, B, n_x, n_y)
        Ie = torch.eye(B.Ne, dtype=self.dtype, device=self.device)
        Io = torch.eye(B.No, dtype=self.dtype, device=self.device)
        Einv = _inv(Eee)
        KxE = self.Kx_e @ Einv
        KyE = self.Ky_oe @ Einv
        P = torch.cat((torch.cat((KxE @ self.Ky_eo, Ie - KxE @ self.Kx_e), 1),
                       torch.cat((-Io + KyE @ self.Ky_eo, -KyE @ self.Kx_e), 1)), 0)
        Q = torch.cat((torch.cat((-self.Kx_o @ self.Ky_oe, -Eoo + self.Kx_o @ self.Kx_o), 1),
                       torch.cat((Eee - self.Ky_eo @ self.Ky_oe, self.Ky_eo @ self.Kx_o), 1)), 0)
        kz2, W = Eig.apply(P @ Q)
        kz = torch.sqrt(kz2)
        kz = torch.where(torch.imag(kz) < 0, -kz, kz)
        self.layers.append(self._layer_S(P, W, kz, thickness))

    def _layer_S(self, P, W, kz, d):
        N = self.B.N
        I = torch.eye(N, dtype=self.dtype, device=self.device)
        Z = torch.zeros(N, N, dtype=self.dtype, device=self.device)
        phase = torch.diag(torch.exp(1j * self.omega * kz * d))
        Hm = _inv(P) @ (W * kz[None, :])
        VfH = _inv(self.Vf) @ Hm
        C1 = torch.cat((W + VfH, (W - VfH) @ phase), 0)
        C2 = torch.cat(((W - VfH) @ phase, W + VfH), 0)
        Ci = _inv(torch.cat((C1, C2), 1))
        Cf = Ci @ torch.cat((2 * I, Z), 0)
        Cb = Ci @ torch.cat((Z, 2 * I), 0)
        Wp = W @ phase
        S11 = Wp @ Cf[:N] + W @ Cf[N:]
        S21 = W @ Cf[:N] + Wp @ Cf[N:] - I
        S12 = Wp @ Cb[:N] + W @ Cb[N:] - I
        S22 = W @ Cb[:N] + Wp @ Cb[N:]
        return [S11, S21, S12, S22]

    def _halfspace(self, epsmu, side):
        V = self._V(epsmu)
        T1 = _inv(self.Vf + V); T2 = self.Vf - V
        if side == "in":
            return [2 * T1 @ V, -T1 @ T2, T1 @ T2, 2 * T1 @ self.Vf]
        return [2 * T1 @ self.Vf, T1 @ T2, -T1 @ T2, 2 * T1 @ V]

    @staticmethod
    def _rs(Sm, Sn, N, dtype, device):
        I = torch.eye(N, dtype=dtype, device=device)
        t1 = _inv(I - Sm[2] @ Sn[1]); t2 = _inv(I - Sn[1] @ Sm[2])
        return [Sn[0] @ (t1 @ Sm[0]), Sm[1] + Sm[3] @ (t2 @ (Sn[1] @ Sm[0])),
                Sn[2] + Sn[0] @ (t1 @ (Sm[2] @ Sn[3])), Sm[3] @ (t2 @ Sn[3])]

    def t_xx(self, eps_in, eps_out, m):
        """Power-normalised forward transmission x <- x into order (m, 0) from (0, 0)."""
        N = self.B.N
        S = self.layers[0]
        for L in self.layers[1:]:
            S = self._rs(S, L, N, self.dtype, self.device)
        S = self._rs(self._halfspace(eps_in, "in"), S, N, self.dtype, self.device)
        S = self._rs(S, self._halfspace(eps_out, "out"), N, self.dtype, self.device)
        io, ir = self.B.index_e(m, 0), self.B.index_e(0, 0)
        kxm, kx0 = torch.real(self.kx_e[io]), torch.real(self.kx_e[ir])

        def kzr(epsmu, kx):
            k = torch.sqrt(torch.as_tensor(epsmu, dtype=self.dtype) - kx ** 2)
            return torch.where(torch.abs(torch.real(k) / torch.imag(k)) < 1e-3, torch.zeros_like(torch.real(k)),
                               torch.real(k))
        kzo, kzi = kzr(eps_out, kxm), kzr(eps_in, kx0)
        norm = torch.sqrt((1 + (kxm / kzo) ** 2) / (1 + (kx0 / kzi) ** 2)) * torch.sqrt(kzo / kzi)
        t = S[0][io, ir] * norm
        return torch.where(torch.isfinite(torch.abs(t)), t, torch.zeros_like(t))


def efficiencies_sym(prob, rho, u):
    """Drop-in for HiLABDeflector.efficiencies (same inputs, same output) using the symmetry-reduced solver."""
    rho = rho.clamp(0, 1)
    t1, t2 = prob.thicknesses(u)
    ty = getattr(prob, "ty", 2)
    n_x, n_y = rho.shape
    dev, dt = prob.device, prob.sim_dtype
    qy = torch.fft.fftfreq(n_y, d=1.0 / n_y, device=dev)
    shift = torch.exp(1j * PI * qy * (n_y - 1) / n_y).to(dt)[None, :]
    out = []
    for i in range(len(prob.lams)):
        B = SymBasis(int(prob.trunc[i]), int(ty), dev)
        sim = _Sim(float(prob.lams[i]), B, prob.Lx, prob.Ly, dt, dev, kx_inc=float(getattr(prob, "inc_kx", [0.0] * len(prob.lams))[i]))
        for d, mat in (((t1, prob.tio2[i]), (t2, prob.sio2[i])) if getattr(prob, "stack", "alt") == "paper" else ((t2, prob.sio2[i]), (t1, prob.tio2[i]))):
            eps = rho.to(dt) * mat + (1 - rho.to(dt)) * prob.air
            eh = torch.fft.fft2(eps) / (n_x * n_y) * shift
            sim.add_layer(d, eh, n_x, n_y)
        t = sim.t_xx(prob.sio2[i], prob.air, prob.orders_m[i])
        out.append(torch.clamp(torch.abs(t) ** 2, 0, 1))
    return torch.stack(out)
