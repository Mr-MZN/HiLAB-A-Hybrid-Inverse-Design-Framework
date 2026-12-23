"""The three-color deflector of the HiLAB paper as an RCWA problem."""
from __future__ import annotations
import math
import numpy as np
import torch


class HiLABDeflector:
    """Achromatic RGB beam deflector, adjoint-differentiable."""

    def __init__(self, lam_nm=(470.0, 550.0, 660.0), orders=(7, 6, 5),
                 period_nm=5000.0, ly_nm=500.0, nx=256, ny=128,
                 t1_bounds=(150.0, 300.0), t2_bounds=(100.0, 350.0),
                 co_patterned=True, order_cap=32, device=None, inc_deg=None, stack="alt"):
        """inc_deg"""
        import torcwa
        import Materials
        self.torcwa, self._Materials = torcwa, Materials
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sim_dtype, self.geo_dtype = torch.complex64, torch.float32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        self.lams = torch.tensor([float(v) for v in lam_nm],
                                 dtype=self.geo_dtype, device=self.device)
        self.orders_m = [int(v) for v in orders]
        self.inc_deg = [float(v) for v in (inc_deg if inc_deg is not None else [0.0] * len(self.orders_m))]
        assert len(self.inc_deg) == len(self.orders_m) == len(lam_nm), "one (wavelength, order, angle) per channel"
        self.inc_kx = [math.sin(math.radians(v)) for v in self.inc_deg]
        self.Lx, self.Ly = float(period_nm), float(ly_nm)
        self.L = [self.Lx, self.Ly]
        self.nx, self.ny = int(nx), int(ny)
        self.t1_bounds = (float(t1_bounds[0]), float(t1_bounds[1]))
        self.t2_bounds = (float(t2_bounds[0]), float(t2_bounds[1]))
        self.co_patterned = bool(co_patterned)
        self.stack = str(stack)

        torcwa.rcwa_geo.dtype = self.geo_dtype
        torcwa.rcwa_geo.device = self.device
        torcwa.rcwa_geo.Lx, torcwa.rcwa_geo.Ly = self.Lx, self.Ly
        torcwa.rcwa_geo.nx, torcwa.rcwa_geo.ny = self.nx, self.ny
        torcwa.rcwa_geo.grid()
        torcwa.rcwa_geo.edge_sharpness = 1000.0

        self.sio2 = (Materials.SiO2.apply(self.lams) ** 2).to(self.sim_dtype)
        self.tio2 = (Materials.TiO2.apply(self.lams) ** 2).to(self.sim_dtype)
        self.air = torch.ones((), dtype=self.sim_dtype, device=self.device)

        n_tio2 = [float(abs(torch.sqrt(v).real)) for v in self.tio2]
        self.trunc = [int(min(order_cap, math.ceil(n * self.Lx / float(l)) + 4))
                      for n, l in zip(n_tio2, self.lams)]

        self._check_achromatic()

    def set_ly(self, ly_nm):
        """Change the y period (HiLAB treats it as a design variable)."""
        self.Ly = float(ly_nm); self.L = [self.Lx, self.Ly]
        self.torcwa.rcwa_geo.Ly = self.Ly; self.torcwa.rcwa_geo.grid()

    def _check_achromatic(self):
        a = self.deflection_angles_deg()
        a0 = [v for v, inc in zip(a, self.inc_deg) if abs(inc) < 1e-9] or a
        spread = max(a0) - min(a0)
        if spread > 1.0:
            raise ValueError(f"orders {self.orders_m} at Lx={self.Lx} are not "
                             f"achromatic: angles {a}, spread {spread:.2f} deg")
        self.angles = a
        self.spread = spread

    def deflection_angles_deg(self):
        return [float(np.degrees(np.arcsin(np.clip(m * float(l) / self.Lx, -1, 1))))
                for m, l in zip(self.orders_m, self.lams)]

    @staticmethod
    def _bounded(u, lo, hi):
        return lo + (hi - lo) * torch.sigmoid(u)

    def thicknesses(self, u):
        """u"""
        return (self._bounded(u[0], *self.t1_bounds),
                self._bounded(u[1], *self.t2_bounds))

    def efficiencies(self, rho, u) -> torch.Tensor:
        """Transmission into the target order per wavelength."""
        if getattr(self, "use_sym", False) and                 float((rho - torch.flip(rho, dims=(-1,))).detach().abs().max()) < 1e-5:
            from rcwa_sym import efficiencies_sym
            self.sym_calls = getattr(self, "sym_calls", 0) + 1
            return efficiencies_sym(self, 0.5 * (rho + torch.flip(rho, dims=(-1,))), u)
        if getattr(self, "use_sym", False):
            self.sym_fallbacks = getattr(self, "sym_fallbacks", 0) + 1
        rho = rho.clamp(0, 1)
        t1, t2 = self.thicknesses(u)
        out = []
        for i in range(len(self.lams)):
            sim = self.torcwa.rcwa(freq=1.0 / self.lams[i],
                                   order=[self.trunc[i], getattr(self, "ty", 2)], L=self.L,
                                   dtype=self.sim_dtype, device=self.device)
            sim.add_input_layer(eps=self.sio2[i])
            sim.add_output_layer(eps=self.air)
            n_in = float(torch.sqrt(self.sio2[i]).real)
            sim.set_incident_angle(inc_ang=math.asin(self.inc_kx[i] / n_in), azi_ang=0.0)
            lay = [(t2, self.sio2[i]), (t1, self.tio2[i])]
            if self.stack == "paper": lay = lay[::-1]
            for d_, m_ in lay:
                sim.add_layer(thickness=d_, eps=rho * m_ + (1 - rho) * self.air)
            sim.solve_global_smatrix()
            m = self.orders_m[i]
            a = sim.S_parameters(orders=[m, 0], direction='forward',
                                 port='transmission', polarization='xx', ref_order=[0, 0])
            b = sim.S_parameters(orders=[m, 0], direction='forward',
                                 port='transmission', polarization='xy', ref_order=[0, 0])
            out.append(torch.clamp((torch.abs(a) ** 2 + torch.abs(b) ** 2).squeeze(), 0, 1))
        return torch.stack(out)

    def fom(self, rho, u, soft: bool = True) -> torch.Tensor:
        """Paper FoM = min over wavelengths."""
        e = self.efficiencies(rho, u)
        if not soft:
            return e.min()
        tau = torch.as_tensor(0.02, dtype=e.dtype, device=e.device)
        n = torch.as_tensor(float(e.shape[0]), dtype=e.dtype, device=e.device)
        return -tau * torch.logsumexp(-e / tau, dim=0) + tau * torch.log(n)

    @torch.no_grad()
    def evaluate(self, rho, u, binarize: bool = True) -> dict:
        """The number to compare against the paper"""
        r = (rho >= 0.5).to(rho.dtype) if binarize else rho
        e = self.efficiencies(r, u)
        t1, t2 = self.thicknesses(u)
        return {"eff": [float(v) for v in e], "fom": float(e.min()),
                "t1_nm": float(t1), "t2_nm": float(t2),
                "fill": float(r.mean())}

    def describe(self) -> str:
        lams = [int(v) for v in self.lams.cpu().numpy()]
        return (f"HiLABDeflector (Small Methods 2025, doi:10.1002/smtd.202500975)\n"
                f"  fused silica / TiO2(t1) / SiO2(t2) / air, "
                f"{'CO-PATTERNED' if self.co_patterned else 'independent'}\n"
                f"  lam={lams} nm  m={self.orders_m}  Lx={self.Lx:.0f} nm  Ly={self.Ly:.0f} nm (fixed)\n"
                f"  angles={[round(a,2) for a in self.angles]} deg, spread={self.spread:.3f} deg\n"
                f"  grid {self.nx}x{self.ny}  truncation={self.trunc}\n"
                f"  t1 in {self.t1_bounds} nm, t2 in {self.t2_bounds} nm\n"
                f"  TARGET to reproduce: FoM 0.247 (eff 24.0/24.7/25.2 % B/G/R)")
