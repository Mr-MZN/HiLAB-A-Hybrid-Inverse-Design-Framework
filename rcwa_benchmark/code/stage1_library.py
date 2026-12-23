"""Stage 1: library of partial TO runs."""
import argparse, json, time
from common import *
from hilab_to import partial_TO

ap = argparse.ArgumentParser()
ap.add_argument("--stack", default="paper")
ap.add_argument("--runs", type=int, default=N_RUNS)
ap.add_argument("--iters", type=int, default=N_ITER)
ap.add_argument("--seed0", type=int, default=0)
ap.add_argument("--out", default=None)
a = ap.parse_args()

OUT = outdir(a.out or a.stack); RD = os.path.join(OUT, "library"); os.makedirs(RD, exist_ok=True)
p = make_problem(a.stack)
print(p.describe()); print(f"stack={a.stack}  truncation x{p.trunc} y{p.ty}  grid {p.nx}x{p.ny}", flush=True)
t0 = time.time()
for r in range(a.runs):
    f = os.path.join(RD, f"run_{r:03d}.npz")
    if os.path.exists(f):
        continue
    seed = a.seed0 + r
    ly = float(np.clip(LY_MEAN + LY_STD * np.random.RandomState(1000 + seed).randn(), *LY_BOUNDS))
    p.set_ly(ly)
    out = partial_TO(p, seed=seed, n_iter=a.iters, r_min=R_MIN_NM, r_max=R_MAX_NM, a_min=A_MIN, a_max=A_MAX,
                     t1_mean=T1_MEAN, t1_std=T1_STD, t2_mean=T2_MEAN, t2_std=T2_STD, save_steps=True)
    rb = (out["rho"] >= 0.5).float()
    eff = eval_binary(p, rb, ly, out["t1_nm"], out["t2_nm"])
    np.savez_compressed(f, rho=out["rho"].cpu().numpy().astype(np.float32), rho_binary=rb.cpu().numpy().astype(np.uint8),
                        steps=np.stack([s["rho"].numpy() for s in out["steps"]]).astype(np.float16),
                        step_eff=np.array([s["eff"] for s in out["steps"]], dtype=np.float32),
                        trace=np.array(out["trace"], dtype=np.float32), eff=np.array(eff, dtype=np.float32),
                        fom=min(eff), ly_nm=ly, t1_nm=out["t1_nm"], t2_nm=out["t2_nm"], seed=seed, sims=a.iters)
    el = time.time() - t0
    print(f"[{r+1:2d}/{a.runs}] soft={out['fom_soft']:.4f} binary={min(eff):.4f} eff={[round(100*v,1) for v in eff]}% "
          f"Ly={ly:.0f} t1={out['t1_nm']:.0f} t2={out['t2_nm']:.0f} fill={float(rb.mean()):.2f} ({el/60:.0f} min)", flush=True)

Z = [np.load(os.path.join(RD, f"run_{r:03d}.npz")) for r in range(a.runs)]
fb = np.array([float(z["fom"]) for z in Z]); b = int(np.argmax(fb))
np.savez_compressed(os.path.join(OUT, "library.npz"), rho=np.stack([z["rho"] for z in Z]),
                    rho_binary=np.stack([z["rho_binary"] for z in Z]), eff=np.stack([z["eff"] for z in Z]), fom=fb,
                    ly_nm=np.array([float(z["ly_nm"]) for z in Z]), t1_nm=np.array([float(z["t1_nm"]) for z in Z]),
                    t2_nm=np.array([float(z["t2_nm"]) for z in Z]))
json.dump({"runs": a.runs, "iters": a.iters, "sims": a.runs * a.iters, "fom_mean": float(fb.mean()), "fom_std": float(fb.std()),
           "fom_best": float(fb.max()), "best_run": b, "best_eff": Z[b]["eff"].tolist()},
          open(os.path.join(OUT, "library.json"), "w"), indent=1)
print(f"STAGE1_DONE {a.runs} runs, {a.runs * a.iters} simulations (one = three colours, forward + adjoint); "
      f"binary FoM {fb.mean():.4f} +/- {fb.std():.4f}, best {fb.max():.4f} (run {b})", flush=True)
