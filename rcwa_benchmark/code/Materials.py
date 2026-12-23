"""Refractive indices (n + ik) of TiO2 and SiO2, interpolated from the tables in Materials_data."""
import os
import numpy as np
import torch
from scipy.interpolate import interp1d

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Materials_data")


class MaterialFromFile:
    def __init__(self, filename):
        data = np.loadtxt(os.path.join(DATA, filename), comments="#")
        self._n = interp1d(data[:, 0], data[:, 1], bounds_error=False, fill_value="extrapolate")
        self._k = interp1d(data[:, 0], data[:, 2], bounds_error=False, fill_value="extrapolate")

    def get_nk(self, lamb0):
        x = lamb0.detach().cpu().numpy()
        return torch.tensor(self._n(x) + 1j * self._k(x), dtype=torch.complex64, device=lamb0.device)


_tio2 = MaterialFromFile("TiO2_Hamed.txt")
_sio2 = MaterialFromFile("SiO2.txt")


class TiO2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lamb0):
        return _tio2.get_nk(lamb0)

    @staticmethod
    def backward(ctx, grad_output):
        return None


class SiO2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lamb0):
        return _sio2.get_nk(lamb0)

    @staticmethod
    def backward(ctx, grad_output):
        return None


