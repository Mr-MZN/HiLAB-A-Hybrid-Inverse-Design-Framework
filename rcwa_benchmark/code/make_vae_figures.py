"""VAE figures (CPU, about a minute): reconstruction of library designs and sweeps of single latent components.

    python make_vae_figures.py --results out        # needs out/hilab/vae.pt, written by stage 2
"""
import argparse, json, os
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import aug_v3
from src.model import ViTVAE

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "out"))
ap.add_argument("--lib", default="library"); ap.add_argument("--hilab", default="hilab"); ap.add_argument("--fig", default=None)
a = ap.parse_args()
R = lambda *q: os.path.join(a.results, *q)
FIG = a.fig or os.path.join(a.results, "..", "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 11})

L = np.load(R(a.lib, "library.npz")); fom128 = np.array([r["fom128"] for r in sorted(json.load(open(R(a.lib, "library_128.json"))), key=lambda r: r["run"])])
blob = torch.load(R(a.hilab, "vae.pt"), weights_only=False, map_location="cpu")
model = ViTVAE(latent_dim=LATENT); model.load_state_dict(blob["state_dict"]); model.eval()
codes = blob["codes"].numpy(); POST = tuple(blob["post"])
_, al, _, _ = aug_v3.align(L)
orig = [(sym((torch.tensor(x) >= 0.5).float()) >= 0.5).float() for x in al]


@torch.no_grad()
def decode(z):
    return postprocess(model.decode(torch.tensor(z, dtype=torch.float32)[None])[0].mean(0), *POST).numpy()


def show(ax, r, cmap="gray_r"):
    ax.imshow(np.asarray(r, float).T, cmap=cmap, vmin=0, vmax=1, aspect="auto", origin="lower", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])


pick = np.argsort(-fom128)[:5]; vm = float(np.abs(codes).max()); err = []
fig, axs = plt.subplots(4, 5, figsize=(11, 6.4), gridspec_kw={"hspace": 0.32, "wspace": 0.08})
for j, i in enumerate(pick):
    rec = decode(codes[i]); d = np.abs(rec - orig[i].numpy()); err.append(float(d.mean()))
    show(axs[0, j], orig[i]); axs[0, j].set_title(f"Original {j + 1}", fontweight="bold")
    im = axs[1, j].imshow(codes[i].reshape(2, 4), cmap="coolwarm", vmin=-vm, vmax=vm); axs[1, j].set_xticks([]); axs[1, j].set_yticks([])
    axs[1, j].set_title(f"Latent {j + 1}", fontweight="bold")
    show(axs[2, j], rec); axs[2, j].set_title(f"Reconstructed {j + 1}", fontweight="bold")
    show(axs[3, j], d, ListedColormap(["black", "red"])); axs[3, j].set_title(f"Error {j + 1}: {100 * d.mean():.2f} %", fontweight="bold")
fig.colorbar(im, ax=axs[1, :], fraction=0.012, pad=0.01)
for r, t in enumerate("abcd"): axs[r, 0].set_ylabel(f"({t})", rotation=0, labelpad=16, va="center", fontweight="bold")
fig.savefig(os.path.join(FIG, "vae_reconstruction.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

b = int(np.argmax(fom128)); z0 = codes[b]; vals = np.linspace(-2, 2, 9)
fig = plt.figure(figsize=(13, 6.6)); gs = fig.add_gridspec(8, 12, wspace=0.06, hspace=0.12)
ax = fig.add_subplot(gs[1:3, 0:2]); ax.imshow(z0.reshape(2, 4), cmap="coolwarm", vmin=-vm, vmax=vm); ax.set_xticks([]); ax.set_yticks([])
for k, v in enumerate(z0): ax.text(k % 4, k // 4, f"{v:.1f}", ha="center", va="center", fontweight="bold")
ax.set_title("(a) Latent vector", fontweight="bold")
ax = fig.add_subplot(gs[4:6, 0:2]); show(ax, decode(z0)); ax.set_title("Decoded pattern", fontweight="bold")
for d in range(8):
    for j, v in enumerate(vals):
        ax = fig.add_subplot(gs[d, 3 + j]); z = z0.copy(); z[d] = v; show(ax, decode(z))
        if d == 0: ax.set_title(f"{v:+.1f}", fontsize=10)
        if j == 0: ax.set_ylabel(f"$z_{d + 1}$", rotation=0, labelpad=14, va="center", fontweight="bold")
fig.text(0.62, 0.93, "(b) One latent component swept from -2 to +2, the others fixed", ha="center", fontweight="bold")
fig.savefig(os.path.join(FIG, "latent_sweep.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
print(f"reconstruction error of the five designs: {[round(100 * e, 2) for e in err]} % of pixels")
print("figures ->", os.path.abspath(FIG))
