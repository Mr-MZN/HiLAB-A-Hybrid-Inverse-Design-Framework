import numpy as np
import pytest
import torch

from src.model import VAELoss, make_loaders_from_arrays_flexible, psnr_from_mse


def test_loaders_accept_both_layouts():
    nhwc = np.random.rand(6, 256, 128, 3).astype(np.float32)
    nchw = np.random.rand(4, 3, 128, 256).astype(np.float32)
    train, val = make_loaders_from_arrays_flexible(nhwc, nchw, batch_size=2, num_workers=0)
    assert next(iter(train))[0].shape == (2, 3, 128, 256)
    assert next(iter(val))[0].shape == (2, 3, 128, 256)


def test_loaders_reject_unnormalized_uint8():
    x = np.zeros((2, 256, 128, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        make_loaders_from_arrays_flexible(x, x, num_workers=0)


@pytest.mark.parametrize("recon_type", ["mse", "l1", "bce"])
def test_loss_is_zero_kl_at_prior(recon_type):
    x = torch.rand(2, 3, 128, 256)
    mu, logvar = torch.zeros(2, 8), torch.zeros(2, 8)
    loss, recon, kld = VAELoss(recon_type=recon_type, kl_weight=0.02)(x, x, mu, logvar)
    assert kld.item() == pytest.approx(0.0, abs=1e-7)
    assert loss.item() == pytest.approx(recon.item(), rel=1e-6)


def test_psnr():
    assert psnr_from_mse(0.01) == pytest.approx(20.0)
    assert psnr_from_mse(0.0) == 99.0
