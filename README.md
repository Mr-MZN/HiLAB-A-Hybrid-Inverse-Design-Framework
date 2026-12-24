# HiLAB: A Hybrid Inverse-Design Framework

[![Paper](https://img.shields.io/badge/Paper-Small%20Methods%202025-blue)](https://onlinelibrary.wiley.com/doi/full/10.1002/smtd.202500975)
[![DOI](https://img.shields.io/badge/DOI-10.1002%2Fsmtd.202500975-green)](https://doi.org/10.1002/smtd.202500975)

Official code repository for the paper:

> **HiLAB: A Hybrid Inverse-Design Framework**
> Reza Marzban, Hamed Abiri, Raphaël Pestourie, Ali Adibi
> *Small Methods*, 2025 — [https://doi.org/10.1002/smtd.202500975](https://doi.org/10.1002/smtd.202500975)

---

## Overview

HiLAB is a hybrid inverse-design framework for nanophotonic devices that combines:

1. **Early-terminated Topological Optimization (TO)** — generates a diverse library of freeform device candidates at reduced simulation cost
2. **Vision Transformer VAE (ViT-VAE)** — compresses the structural library into a compact 8-dimensional latent space
3. **Bayesian Optimization (BO)** — co-optimizes device geometry and hyperparameters within the latent space

This pipeline achieves an **order-of-magnitude reduction** in full electromagnetic simulations, demonstrated on an achromatic beam deflector with balanced ~25% diffraction efficiencies at 470 nm, 550 nm, and 660 nm.

```
Early-Stopped TO Library  →  ViT-VAE Latent Space  →  Bayesian Search  →  Optimized Device
     (diverse structures)         (z ∈ ℝ⁸)             (z + hyperparams)
```

---

## Why not topology optimization alone?

![Five TO runs from random starts](sample_figs_demo/TO_local_optima.gif)

Topology optimization follows the gradient of a strongly non-convex objective, so where a run ends depends on where it
starts. In the animation above, the same optimizer is started from five random patterns on a two-color (green and red)
version of the deflector, and it ends in five different designs whose worst-color efficiencies range from 6 % to 59 %.
Two of the runs also lose much of their efficiency when the pattern is pushed toward a binary, fabricable design. Each
run is a local optimum, and no single run tells how good the best reachable device is, so the usual remedy is to repeat
TO many times and keep the best run, which costs thousands of simulations. HiLAB uses the same simulations differently:
a small set of short TO runs becomes a library, the ViT-VAE turns it into a smooth latent space, and the search moves
across that space between the local optima in place of restarting from scratch.

---

## Sample Results

### VAE Reconstruction Validation

*Original structures (a), their 8-dimensional latent representations (b), reconstructions (c), and pixel-wise reconstruction error (d):*

![VAE Reconstruction](sample_figs_demo/Fig_2.PNG)

### Latent Space Exploration

*Sweeping individual latent dimensions (−2 → +2) while keeping others fixed reveals smooth, meaningful variation in generated device patterns:*

![Latent Space Variations](sample_figs_demo/Fig_4.PNG)

### Optimizer Convergence

*Device patterns and FoM convergence across R/G/B wavelengths for two optimized samples:*

![Sample 35](sample_figs_demo/sample35_FoM.png)

![Sample 84](sample_figs_demo/sample84_FoM.png)

---

## Benchmark against topology optimization (RCWA)

The folder [`rcwa_benchmark/`](rcwa_benchmark/) holds a complete, repeatable benchmark of HiLAB against conventional
topology optimization on the three-color deflector, simulated with RCWA. It contains the
code of every stage, the stored results of the reference run, and scripts to check and repeat them.

| Comparison | HiLAB (simulations) | TO (simulations) | Gain |
|---|---|---|---|
| HiLAB vs TO, 70 runs × 200 iterations | 0.343 (1,511) | 0.266 (14,000) | +29.0 % |
| HiLAB vs TO, 70 runs × 75 iterations | 0.343 (1,511) | 0.252 (5,250) | +36.2 % |
| HiLAB vs TO followed by HiLAB's fine-tune stage | 0.343 (1,511) | 0.294 (5,347) | +16.6 % |

![FoM against simulations](rcwa_benchmark/figures/fom_vs_simulations.png)

HiLAB reaches a higher figure of merit (the lowest of the three diffraction efficiencies) with about one ninth of the
simulations of 70 TO runs. The TO curves show the best, the mean (with one standard deviation) and the worst of the runs
as the budget grows.

See [`rcwa_benchmark/README.md`](rcwa_benchmark/README.md) for the method, the setup and how to repeat the runs.

---

## Installation

```bash
git clone https://github.com/Mr-MZN/HiLAB-A-Hybrid-Inverse-Design-Framework.git
cd HiLAB-A-Hybrid-Inverse-Design-Framework
pip install -r requirements.txt
```

---

## Quick check

The fastest way to see the code run is to re-simulate the stored benchmark designs with the RCWA solver. It takes about
four minutes on a CUDA GPU and needs the extra packages of the benchmark:

```bash
pip install -r rcwa_benchmark/code/requirements.txt
cd rcwa_benchmark/code
python -u verify_reference.py
```

The script prints `VERIFY_OK` when every figure of merit agrees with the stored value. The unit tests of the model
utilities need no GPU and run in a few seconds with `python -m pytest` from the repository root.

---

## Usage

### 1. Build the model

```python
from src.model import ViTVAE, VAELoss

model = ViTVAE(latent_dim=8)
model.unfreeze_last_k_vit_blocks(k=2)   # fine-tune last 2 ViT blocks
```

### 2. Wrap your structure arrays into DataLoaders

```python
from src.model import make_loaders_from_arrays_flexible

# Arrays shape: (N, 256, 128, 3) or (N, 3, 128, 256), float32 in [0, 1]
train_loader, val_loader = make_loaders_from_arrays_flexible(
    train_images, test_images,
    batch_size=16,
    num_workers=4,
)
```

### 3. Train with VAE loss

```python
import torch

criterion = VAELoss(recon_type="mse", kl_weight=1e-3)
optimizer = torch.optim.Adam(
    [p for p in model.parameters() if p.requires_grad], lr=1e-4
)

for imgs, _ in train_loader:
    recon, mu, logvar = model(imgs)
    loss, _, _ = criterion(recon, imgs, mu, logvar)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### 4. Run the ViT fine-tuning sweep (ablation)

```python
from src.model import sweep_thaw_depths_with_loaders

results, curves = sweep_thaw_depths_with_loaders(
    train_loader, val_loader,
    thaw_depths=[0, 1, 2, 4, 6, 12],
    epochs_per_setting=5,
    latent_dim=8,
    recon_type="mse",
    kl_weight=1e-3,
    lr=1e-4,
)
```

---

## Citation

If you use HiLAB in your research, please cite:

```bibtex
@article{marzban2025hilab,
  title   = {HiLAB: A Hybrid Inverse-Design Framework},
  author  = {Marzban, Reza and Abiri, Hamed and Pestourie, Rapha{\"e}l and Adibi, Ali},
  journal = {Small Methods},
  volume  = {9},
  number  = {11},
  pages   = {e00975},
  year    = {2025},
  doi     = {10.1002/smtd.202500975},
  url     = {https://doi.org/10.1002/smtd.202500975}
}
```

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

## Contact

- **Author**: Reza Marzban
- **GitHub**: [@Mr-MZN](https://github.com/Mr-MZN)
- **Paper**: [https://doi.org/10.1002/smtd.202500975](https://doi.org/10.1002/smtd.202500975)
