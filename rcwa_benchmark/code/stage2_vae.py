"""Stage 2: training images and ViT-VAE."""
import argparse, json, time
from common import *
from src.model import ViTVAE, VAELoss, make_loaders_from_arrays_flexible

ap = argparse.ArgumentParser()
ap.add_argument("--stack", default="paper")
ap.add_argument("--epochs1", type=int, default=60)
ap.add_argument("--epochs2", type=int, default=60)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--target", type=float, default=0.01)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lib", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--aug", default="paper")
a = ap.parse_args()
OUT = outdir(a.out) if a.out else out2(a.stack); dev = torch.device("cuda")
L = np.load(os.path.join(outdir(a.lib or a.stack), "library.npz"))
base = [torch.tensor(r).float() for r in L["rho"]]
orig = [(b >= 0.5).float() for b in base]
S3 = None
if a.aug.startswith("v3"):
    import aug_v3

    @torch.no_grad()
    def vit_features(imgs, bs=32):
        m = ViTVAE(latent_dim=LATENT).to(dev).eval(); out = []
        for k in range(0, len(imgs), bs):
            x = torch.stack([t.T for t in imgs[k:k + bs]])[:, None].repeat(1, 3, 1, 1).to(dev)
            out.append(m.encoder(pixel_values=m.resize_for_vit(x)).last_hidden_state[:, 0].cpu())
        del m; torch.cuda.empty_cache(); return torch.cat(out).numpy()
    base, orig, S3, AUG_INFO = aug_v3.build(os.path.join(outdir(a.lib or a.stack), "library"), L, a.aug, a.seed, AUG_N,
                                            gate=vit_features, log=lambda m: print(m, flush=True))


def blur(x, s):
    r = max(1, int(round(3 * s))); g = torch.exp(-(torch.arange(-r, r + 1).float() ** 2) / (2 * s * s)); g = g / g.sum()
    t = F.conv2d(F.pad(x[None, None], (r, r, 0, 0), mode="circular"), g.view(1, 1, 1, -1))
    return F.conv2d(F.pad(t, (0, 0, r, r), mode="circular"), g.view(1, 1, -1, 1))[0, 0]


def morph(x, op, k):
    t = F.pad(x[None, None], (k // 2,) * 4, mode="circular")
    return (F.max_pool2d(t, k, stride=1) if op == "dilate" else -F.max_pool2d(-t, k, stride=1))[0, 0]


rng = np.random.RandomState(a.seed)
S = list(orig); OPS = [("none", 0), ("erode", 3), ("dilate", 3), ("erode", 5), ("dilate", 5)]
if a.aug == "v2":
    LD = os.path.join(outdir(a.lib or a.stack), "library"); late = []
    for r in range(len(base)):
        st = np.load(os.path.join(LD, f"run_{r:03d}.npz"))["steps"].astype(np.float32)
        late += [torch.tensor(x) for x in st[-15:]]
    S += [(x >= 0.5).float() for x in late]
    pool = base + late
    while len(S) < AUG_N:
        x = blur(pool[rng.randint(len(pool))], float((1.0, 1.5, 2.0)[rng.randint(3)]))
        fld = blur(torch.tensor(rng.randn(*x.shape).astype(np.float32)), 8.0); fld = fld / (fld.std() + 1e-9)
        thr = 0.5 + 0.12 * fld.clamp(-2, 2) / 2 + rng.uniform(-0.08, 0.08)
        x = (x >= thr).float(); x = ((x + torch.flip(x, dims=(-1,))) >= 1).float() if rng.rand() < 0.5 else ((x + torch.flip(x, dims=(-1,))) > 0).float()
        S.append(x)
    print(f"[vae2] augmentation v2: {len(orig)} library designs, {len(late)} late TO iterations, {AUG_N - len(orig) - len(late)} local edge moves", flush=True)
while len(S) < AUG_N:
    x = base[rng.randint(len(base))]; kind = rng.randint(3)
    if kind < 2:
        x = blur(x, float((1.5, 2.0, 2.5)[rng.randint(3)]))
    x = (x >= 0.5).float()
    if kind > 0:
        op, k = OPS[1 + rng.randint(4)]; x = morph(x, op, k)
    S.append(x)
if S3 is not None: S = S3
to3 = lambda s: np.repeat(np.stack([t.numpy() for t in s]).astype(np.float32)[..., None], 3, axis=-1)
arr = to3(S); idx = np.random.RandomState(0).permutation(len(arr)); nv = len(arr) // 10
train = np.concatenate([arr[idx[nv:]]] + [to3(orig)] * 10)
tl, vl = make_loaders_from_arrays_flexible(train, arr[idx[:nv]], batch_size=a.batch, num_workers=0)
print(f"[vae2] train {len(train)} (library designs x10 included), validation {nv}", flush=True)

torch.manual_seed(a.seed); np.random.seed(a.seed)
model = ViTVAE(latent_dim=LATENT).to(dev); model.unfreeze_last_k_vit_blocks(k=2)
POSTS = [(2.0, 0.6), (2.0, 0.5), (1.0, 0.5)]


@torch.no_grad()
def library_check():
    model.eval(); codes, recs = [], []; err = {q: [] for q in POSTS}; mse = []
    for o in orig:
        x = o.T[None, None].repeat(1, 3, 1, 1).to(dev); mu, _ = model.encode(x); img = model.decode(mu)[0].mean(0)
        codes.append(mu[0].cpu()); recs.append(img.T.cpu().numpy()); mse.append(float(((img.T.cpu() - o) ** 2).mean()))
        tgt = sym(o.to(dev))
        for q in POSTS:
            err[q].append(float((postprocess(img, *q) != (tgt >= 0.5).float()).float().mean()))
    return torch.stack(codes), recs, float(np.mean(mse)), {q: (float(np.mean(v)), float(np.max(v))) for q, v in err.items()}


hist = []; t0 = time.time()


def phase(name, epochs, kl_w, lr):
    crit = VAELoss(recon_type="bce", kl_weight=kl_w, binarization_weight=BIN_W)
    opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tl), eta_min=lr / 20)
    for ep in range(epochs):
        model.train(); tr = []
        for im, _ in tl:
            im = im.to(dev); rec, mu, lv = model(im); loss, rl, kl = crit(rec, im, mu, lv)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tr.append(float(rl))
        model.eval(); mse = []
        with torch.no_grad():
            for im, _ in vl:
                im = im.to(dev); mu, _ = model.encode(im); mse.append(float(((model.decode(mu) - im) ** 2).mean()))
        _, _, lm, err = library_check(); e = min(v[0] for v in err.values())
        hist.append({"phase": name, "epoch": ep, "kl_w": kl_w, "train_bce": float(np.mean(tr)), "val_mse": float(np.mean(mse)),
                     "library_mse": lm, "library_pixel_error": e})
        print(f"[vae2] {name} epoch {ep:02d} train BCE {np.mean(tr):.4f}  val MSE {np.mean(mse):.4f}  library MSE {lm:.4f}  "
              f"library pixel error {100 * e:.2f} % ({(time.time() - t0) / 60:.0f} min)", flush=True)
    return e


e = phase("paper-KL", a.epochs1, KL_W, a.lr)
if e > a.target:
    print(f"[vae2] library pixel error {100 * e:.2f} % > {100 * a.target:.0f} %: phase 2 with KL weight {KL_W / 10}", flush=True)
    e = phase("low-KL", a.epochs2, KL_W / 10, a.lr / 2)
codes, recs, lib_mse, err = library_check()
post = min(POSTS, key=lambda q: err[q][0])
torch.save({"state_dict": model.state_dict(), "latent_dim": LATENT, "codes": codes, "history": hist, "post": post,
            "train": vars(a)}, os.path.join(OUT, "vae.pt"))
np.savez_compressed(os.path.join(OUT, "vae_recon.npz"), codes=codes.numpy(), recon=np.stack(recs).astype(np.float32))
json.dump({"history": hist, "library_recon_mse": lib_mse, "post": post, "val_mse": hist[-1]["val_mse"],
           "library_pixel_error": {f"{q[0]}/{q[1]}": {"mean": err[q][0], "max": err[q][1]} for q in POSTS},
           "reconstructed": bool(err[post][0] <= a.target), "code_std": codes.std(0).tolist()},
          open(os.path.join(OUT, "vae.json"), "w"), indent=1)
print(f"STAGE2V2_DONE val MSE {hist[-1]['val_mse']:.4f} (paper 0.0048), library MSE {lib_mse:.4f}, post-processing "
      f"sigma {post[0]} threshold {post[1]}: library pixel error mean {100 * err[post][0]:.2f} %, max {100 * err[post][1]:.2f} % "
      f"({'reconstructed' if err[post][0] <= a.target else 'NOT below the 1 % target'})", flush=True)
