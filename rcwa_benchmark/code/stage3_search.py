"""Stage 3: Gaussian-process search over the latent code, Ly, t1 and t2."""
import argparse, json, time
from common import *
from src.model import ViTVAE
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, ExpSineSquared, ConstantKernel, WhiteKernel

ap = argparse.ArgumentParser()
ap.add_argument("--stack", default="paper")
ap.add_argument("--evals", type=int, default=N_BO)
ap.add_argument("--gamma", type=float, default=2.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lib", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()
OUT = outdir(a.out) if a.out else out2(a.stack); dev = torch.device("cuda"); p = make_problem(a.stack)
L = np.load(os.path.join(outdir(a.lib or a.stack), "library.npz"))
blob = torch.load(os.path.join(OUT, "vae.pt"), weights_only=False)
model = ViTVAE(latent_dim=LATENT).to(dev); model.load_state_dict(blob["state_dict"]); model.eval()
codes = blob["codes"].numpy(); D = LATENT; POST = tuple(blob["post"])
LEVEL = SEARCH_LEVEL
print(f"[bo2] search level {LEVEL}, post-processing sigma {POST[0]} threshold {POST[1]}", flush=True)


@torch.no_grad()
def decode(z):
    return postprocess(model.decode(torch.tensor(z, dtype=torch.float32, device=dev)[None])[0].mean(0), *POST)


PB = np.array([LY_BOUNDS, T1_BOUNDS, T2_BOUNDS])
def phys(v): return PB[:, 0] + (np.clip(v, -1, 1) + 1) / 2 * (PB[:, 1] - PB[:, 0])
def unphys(q): return 2 * (np.asarray(q) - PB[:, 0]) / (PB[:, 1] - PB[:, 0]) - 1
lo = np.concatenate([codes.min(0) - 1.0, -np.ones(3)]); hi = np.concatenate([codes.max(0) + 1.0, np.ones(3)]); span = hi - lo

LOG = os.path.join(OUT, "bo_log.npz")
X, E, R, Q = [], [], [], []
if os.path.exists(LOG):
    z = np.load(LOG); X, E, R, Q = list(z["X"]), list(z["eff"]), list(z["rho"]), list(z["phys"])
    print(f"[bo2] resumed with {len(X)} evaluations, best {max(e.min() for e in E):.4f}", flush=True)
def save(): np.savez_compressed(LOG, X=np.array(X), eff=np.array(E, dtype=np.float32), rho=np.array(R), phys=np.array(Q))
def push(x):
    ly, t1, t2 = phys(x[D:]); rho = decode(x[:D]); e = eval_at(p, rho, ly, t1, t2, LEVEL)
    X.append(np.asarray(x, dtype=np.float64)); E.append(np.array(e)); R.append(rho.cpu().numpy().astype(np.uint8)); Q.append(np.array([ly, t1, t2]))
    return min(e), e, (ly, t1, t2)

n_init = len(codes); t0 = time.time()
for i in range(len(X), n_init):
    f, e, q = push(np.concatenate([codes[i], unphys([L["ly_nm"][i], L["t1_nm"][i], L["t2_nm"][i]])]))
    print(f"  init {i+1:2d}/{n_init} FoM={f:.4f} (library, search level of version 1: {L['fom'][i]:.4f}) "
          f"eff={[round(100*v,1) for v in e]}%", flush=True)
save()


def kernel(d):
    return (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3), nu=2.5)
            + ConstantKernel(0.5, (1e-3, 1e3)) * RBF(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3))
            * ExpSineSquared(length_scale=1.0, periodicity=3.0, periodicity_bounds=(0.5, 20.0))
            + WhiteKernel(1e-4, (1e-8, 1e-1)))


rng = np.random.RandomState(a.seed + 7919 * len(X)); side, succ, fail = 0.4, 0, 0; d = D + 3; kinds = {"trust": 0, "phys": 0, "interp": 0}
while len(X) < n_init + a.evals:
    Xa = np.array(X); Ya = np.array([e.min() for e in E]); xb = Xa[int(np.argmax(Ya))]
    gp = GaussianProcessRegressor(kernel=kernel(d), normalize_y=True, alpha=1e-6, n_restarts_optimizer=1,
                                  random_state=int(rng.randint(1 << 30))).fit(Xa, Ya)
    n = 2048; mask = rng.rand(n, d) < 0.5; mask[np.arange(n), rng.randint(d, size=n)] = True
    c_tr = np.clip(xb + mask * (rng.rand(n, d) - 0.5) * side * span, lo, hi)
    top = Xa[np.argsort(-Ya)[:10]]; n = 1024
    c_ph = top[rng.randint(len(top), size=n)].copy(); c_ph[:, D:] = rng.uniform(-1, 1, size=(n, 3))
    i1, i2 = rng.randint(len(codes), size=n), rng.randint(len(codes), size=n); t = rng.uniform(-0.2, 1.2, size=(n, 1))
    c_in = np.concatenate([codes[i1] + t * (codes[i2] - codes[i1]) + 0.2 * rng.randn(n, D), rng.uniform(-1, 1, size=(n, 3))], 1)
    cand = np.vstack([c_tr, c_ph, np.clip(c_in, lo, hi)])
    mu, sd = gp.predict(cand, return_std=True); j = int(np.argmax(mu + a.gamma * sd))
    kinds["trust" if j < 2048 else "phys" if j < 3072 else "interp"] += 1
    f, e, q = push(cand[j]); k = len(X) - n_init; better = f > Ya.max() + 1e-4
    succ, fail = (succ + 1, 0) if better else (0, fail + 1)
    if succ >= 3: side, succ = min(2 * side, 1.6), 0
    if fail >= 10: side, fail = side / 2, 0
    if side < 0.05: side = 0.8
    if k % 10 == 0 or better:
        save()
        print(f"  bo {k:3d}/{a.evals} FoM={f:.4f} best={max(f, Ya.max()):.4f} eff={[round(100*v,1) for v in e]}% "
              f"Ly={q[0]:.0f} t1={q[1]:.0f} t2={q[2]:.0f} side={side:.2f} picks={kinds} ({(time.time() - t0) / 60:.0f} min)", flush=True)
save()
Y = np.array([e.min() for e in E]); b = int(np.argmax(Y))
json.dump({"best_fom": float(Y[b]), "best_eval": b, "best_eff": E[b].tolist(), "ly_nm": float(Q[b][0]), "t1_nm": float(Q[b][1]),
           "t2_nm": float(Q[b][2]), "n_init": n_init, "n_bo": a.evals, "fom": Y.tolist(), "level": LEVEL, "picks": kinds,
           "decoded_library": Y[:n_init].tolist(),
           "best_per_70": [float(Y[n_init + j:n_init + j + 70].max()) for j in range(0, a.evals, 70)]},
          open(os.path.join(OUT, "bo.json"), "w"), indent=1)
print(f"STAGE3V2_DONE best FoM {Y[b]:.4f} at level {LEVEL} eff {[round(100*v,1) for v in E[b]]}% (470/550/660) Ly={Q[b][0]:.0f} "
      f"t1={Q[b][1]:.0f} t2={Q[b][2]:.0f}; decoded library best {Y[:n_init].max():.4f}, mean {Y[:n_init].mean():.4f}", flush=True)
