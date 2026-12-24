import os
import math
import random
from typing import List, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import ViTModel

# =========================
#  Utilities
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def psnr_from_mse(mse: float, max_val: float = 1.0) -> float:
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((max_val ** 2) / mse)


def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =========================
#  Model
# =========================
class ViTVAE(nn.Module):
    """
    ViT encoder (CLS token -> latent) + lightweight ConvTranspose decoder to (3, 128, 256).
    """
    def __init__(self, latent_dim=8, vit_name='google/vit-base-patch16-224-in21k'):
        super().__init__()
        self.resize_for_vit = nn.Upsample(size=(224, 224), mode='bilinear', align_corners=False)
        self.encoder = ViTModel.from_pretrained(vit_name)
        self.encoder_hidden_size = self.encoder.config.hidden_size  # 768 for ViT-B

        self.fc_mu = nn.Linear(self.encoder_hidden_size, latent_dim)
        self.fc_logvar = nn.Linear(self.encoder_hidden_size, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, 512 * 4 * 8)   # seed (512, 4, 8)
        self.decoder = nn.Sequential(
            nn.Unflatten(dim=1, unflattened_size=(512, 4, 8)),                 # (512, 4, 8)
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),  # (256, 8, 16)
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # (128, 16, 32)
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # (64, 32, 64)
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),    # (32, 64, 128)
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),     # (3, 128, 256)
            nn.Sigmoid()
        )

    # ---- freezing helpers ----
    def freeze_all_vit(self):
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_last_k_vit_blocks(self, k: int, also_unfreeze_ln_head: bool = True, also_unfreeze_embeddings: bool = False):
        # Freeze everything first
        self.freeze_all_vit()
        # Optionally unfreeze embeddings
        if also_unfreeze_embeddings and hasattr(self.encoder, "embeddings"):
            for p in self.encoder.embeddings.parameters():
                p.requires_grad = True
        # Unfreeze last-k blocks
        assert hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer")
        blocks = self.encoder.encoder.layer
        if k > 0:
            for blk in blocks[-k:]:
                for p in blk.parameters():
                    p.requires_grad = True
        # Optionally unfreeze final LN / pooler
        if also_unfreeze_ln_head:
            if hasattr(self.encoder, "layernorm"):
                for p in self.encoder.layernorm.parameters():
                    p.requires_grad = True
            if hasattr(self.encoder, "pooler") and self.encoder.pooler is not None:
                for p in self.encoder.pooler.parameters():
                    p.requires_grad = True

    # ---- VAE core ----
    def encode(self, x):
        x224 = self.resize_for_vit(x)  # (B,3,224,224)
        enc_out = self.encoder(pixel_values=x224)
        cls = enc_out.last_hidden_state[:, 0, :]
        mu = self.fc_mu(cls)
        logvar = self.fc_logvar(cls)
        return mu, logvar

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.decoder_input(z)
        return self.decoder(h)  # (B,3,128,256)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


# =========================
#  Loss
# =========================
class VAELoss(nn.Module):
    def __init__(self, recon_type="mse", kl_weight=1e-3, recon_weight=1.0, binarization_weight=0.0):
        super().__init__()
        self.recon_type = recon_type
        self.kl_weight = kl_weight
        self.recon_weight = recon_weight
        self.binarization_weight = binarization_weight

    def forward(self, recon, x, mu, logvar):
        if self.recon_type == "mse":
            recon_loss = F.mse_loss(recon, x, reduction="mean")
        elif self.recon_type == "l1":
            recon_loss = F.l1_loss(recon, x, reduction="mean")
        elif self.recon_type == "bce":
            recon_loss = F.binary_cross_entropy(recon, x, reduction="mean")
        else:
            raise ValueError("Unknown recon_type")

        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        bin_reg = torch.mean(recon * (1 - recon)) if self.binarization_weight > 0 else 0.0
        loss = self.recon_weight * recon_loss + self.kl_weight * kld + self.binarization_weight * bin_reg
        return loss, recon_loss.detach(), kld.detach()


# =========================
#  Data: from your arrays
# =========================
def make_loaders_from_arrays_flexible(
    train_images,          # np.ndarray or torch.Tensor
    test_images,           # np.ndarray or torch.Tensor
    batch_size: int = 16,
    num_workers: int = 4,
    normalize_from_uint8: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Accepts:
      - NumPy or Torch arrays
      - Either NHWC (N, H, W, C) with C=3 and H=256, W=128
        or   NCHW (N, 3, 128, 256)
    Returns NCHW float tensors in [0,1].
    """

    def to_tensor_nchw(x):
        # Convert to torch tensor (no copy if already tensor)
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        elif not isinstance(x, torch.Tensor):
            raise TypeError("Expected np.ndarray or torch.Tensor")

        # If uint8 0..255 and user didn’t request normalization, warn-raise
        if x.dtype == torch.uint8 and not normalize_from_uint8:
            raise ValueError("Input is uint8; pass normalize_from_uint8=True or normalize beforehand.")

        # Normalize if requested
        if normalize_from_uint8 and x.dtype == torch.uint8:
            x = x.float() / 255.0
        else:
            x = x.float()

        # Detect shape layout
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor/array, got shape {tuple(x.shape)}")

        if x.shape[1] == 3 and x.shape[2] == 128 and x.shape[3] == 256:
            # Already NCHW
            pass
        elif x.shape[-1] == 3 and x.shape[1] == 256 and x.shape[2] == 128:
            # NHWC -> NCHW with (H=256, W=128) -> (C=3, H=128, W=256)
            x = x.permute(0, 3, 2, 1)
        else:
            raise ValueError(
                f"Unexpected shape {tuple(x.shape)}. "
                "Supported: (N,3,128,256) or (N,256,128,3)."
            )

        # Ensure range [0,1]
        if x.min() < -1e-6 or x.max() > 1.0 + 1e-6:
            raise ValueError("Values out of [0,1]. Normalize your inputs or set normalize_from_uint8=True.")

        return x.contiguous()

    train_t = to_tensor_nchw(train_images)
    test_t  = to_tensor_nchw(test_images)

    # dummy labels so loop can unpack (imgs, _)
    train_ds = TensorDataset(train_t, torch.zeros(len(train_t)))
    test_ds  = TensorDataset(test_t,  torch.zeros(len(test_t)))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=pin)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader
# =========================
#  Train / Eval
# =========================
def make_optimizer(model, lr=1e-4, weight_decay=0.0):
    params = [p for p in model.parameters() if p.requires_grad]
    return optim.Adam(params, lr=lr, weight_decay=weight_decay)


def run_one_epoch(model, loader, optimizer, criterion, device, train=True):
    model.train() if train else model.eval()

    running_loss = 0.0
    running_mse = 0.0
    running_psnr = 0.0
    n_imgs = 0

    pbar = tqdm(loader, leave=False)
    for batch in pbar:
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            imgs = batch[0]
        else:
            imgs = batch  # fallback

        imgs = imgs.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            recon, mu, logvar = model(imgs)
            loss, recon_mse, kld = criterion(recon, imgs, mu, logvar)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        bsz = imgs.size(0)
        running_loss += loss.item() * bsz
        batch_mse = F.mse_loss(recon, imgs, reduction="mean").item()
        running_mse += batch_mse * bsz
        running_psnr += psnr_from_mse(batch_mse) * bsz
        n_imgs += bsz

        pbar.set_description(f"{'Train' if train else 'Eval'} loss {loss.item():.4f} | MSE {batch_mse:.4f}")

    avg_loss = running_loss / max(1, n_imgs)
    avg_mse = running_mse / max(1, n_imgs)
    avg_psnr = running_psnr / max(1, n_imgs)
    return {"loss": avg_loss, "mse": avg_mse, "psnr": avg_psnr}
def save_grid(imgs, path, nrow=4):
    """imgs: Tensor (B,3,H,W) in [0,1]"""
    b, c, h, w = imgs.shape
    ncol = nrow
    nrow = int(math.ceil(b / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol*2, nrow*2))
    axes = axes.flatten()
    for i in range(len(axes)):
        axes[i].axis("off")
        if i < b:
            img = imgs[i].permute(1,2,0).cpu().numpy()
            axes[i].imshow(img)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

# =========================
#  Sweep
# =========================
def sweep_thaw_depths_with_loaders(
    train_loader: DataLoader,
    val_loader: DataLoader,
    thaw_depths: List[int],
    epochs_per_setting: int = 5,
    latent_dim: int = 8,
    recon_type: str = "mse",
    kl_weight: float = 1e-3,
    lr: float = 1e-4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_grid_examples: bool = True,
):
    set_seed(123)

    results = []
    all_curves: Dict[int, List[float]] = {}

    for k in thaw_depths:
        print("\n" + "=" * 80)
        print(f"Setting: Unfreeze last {k} ViT blocks")
        print("=" * 80)

        model = ViTVAE(latent_dim=latent_dim)
        model.unfreeze_last_k_vit_blocks(k=k, also_unfreeze_ln_head=True, also_unfreeze_embeddings=False)
        model = model.to(device)

        print(f"Trainable parameters: {count_trainable_params(model):,}")

        criterion = VAELoss(recon_type=recon_type, kl_weight=kl_weight)
        optimizer = make_optimizer(model, lr=lr)

        val_mse_curve = []

        for epoch in range(1, epochs_per_setting + 1):
            print(f"\n[Thaw={k}] Epoch {epoch}/{epochs_per_setting}")
            train_metrics = run_one_epoch(model, train_loader, optimizer, criterion, device, train=True)
            val_metrics   = run_one_epoch(model, val_loader,   optimizer, criterion, device, train=False)

            print(f"Train: loss={train_metrics['loss']:.4f} | MSE={train_metrics['mse']:.6f} | PSNR={train_metrics['psnr']:.2f} dB")
            print(f"Val  : loss={val_metrics['loss']:.4f} | MSE={val_metrics['mse']:.6f} | PSNR={val_metrics['psnr']:.2f} dB")

            val_mse_curve.append(val_metrics["mse"])

            if save_grid_examples and epoch == epochs_per_setting:
                model.eval()
                with torch.no_grad():
                    imgs, _ = next(iter(val_loader))
                    imgs = imgs[:8].to(device)
                    recon, _, _ = model(imgs)
                    os.makedirs("examples", exist_ok=True)
                    save_grid(imgs, f"examples/input_thaw{k}.png")
                    save_grid(recon, f"examples/recon_thaw{k}.png")
                    print(f"Saved examples: examples/input_thaw{k}.png, examples/recon_thaw{k}.png")

        all_curves[k] = val_mse_curve
        agg = sum(val_mse_curve[-2:]) / 2.0 if len(val_mse_curve) >= 2 else val_mse_curve[-1]
        results.append({"thaw_blocks": k, "val_mse": agg})

    # Plot standard curve
    xs = [r["thaw_blocks"] for r in results]
    ys = [r["val_mse"] for r in results]
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    xs = [xs[i] for i in order]; ys = [ys[i] for i in order]

    os.makedirs("figures", exist_ok=True)
    plt.figure(figsize=(7,5))
    plt.plot(xs, ys, marker="o")
    plt.xlabel("Number of unfrozen ViT encoder blocks (last-k)")
    plt.ylabel("Validation reconstruction MSE (lower is better)")
    plt.title("Effect of partial ViT fine-tuning on reconstruction quality (your dataset)")
    plt.grid(True); plt.tight_layout()
    plt.savefig("figures/standard_curve_vit_thaw_vs_mse.png", dpi=180)
    print("\nSaved curve to figures/standard_curve_vit_thaw_vs_mse.png")

    # Per-setting curves
    plt.figure(figsize=(7,5))
    for k, curve in sorted(all_curves.items(), key=lambda kv: kv[0]):
        plt.plot(range(1, len(curve)+1), curve, marker=".", label=f"thaw={k}")
    plt.xlabel("Epoch"); plt.ylabel("Val MSE")
    plt.title("Per-setting validation curves (your dataset)")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig("figures/val_curves_by_thaw.png", dpi=180)
    print("Saved per-setting curves to figures/val_curves_by_thaw.png")

    print("\nSummary (smaller MSE is better):")
    for r in sorted(results, key=lambda d: d["thaw_blocks"]):
        print(f"  thaw={r['thaw_blocks']:>2d} -> Val MSE ~ {r['val_mse']:.6f}")

    return results, all_curves

