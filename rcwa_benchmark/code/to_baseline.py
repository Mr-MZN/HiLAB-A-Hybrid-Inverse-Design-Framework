"""Baseline: independent conventional TO runs."""
import argparse, json, time
from common import *
from hilab_to import partial_TO

ap = argparse.ArgumentParser()
ap.add_argument("--stack", default="paper")
ap.add_argument("--runs", type=int, default=70)
ap.add_argument("--iters", type=int, default=75)
ap.add_argument("--name", default="to_baseline")
a = ap.parse_args()
OUT = outdir("to_baseline"); RD = os.path.join(OUT, a.name); os.makedirs(RD, exist_ok=True)
p = make_problem(a.stack); t0 = time.time()
for r in range(a.runs):
    f = os.path.join(RD, f"run_{r:03d}.npz")
    if os.path.exists(f):
        continue
    seed = 5000 + r
    ly = float(np.clip(LY_MEAN + LY_STD * np.random.RandomState(1000 + seed).randn(), *LY_BOUNDS))
    p.set_ly(ly)
    out = partial_TO(p, seed=seed, n_iter=a.iters, r_min=R_MIN_NM, r_max=R_MAX_NM, a_min=A_MIN, a_max=A_MAX,
                     t1_mean=T1_MEAN, t1_std=T1_STD, t2_mean=T2_MEAN, t2_std=T2_STD, save_steps=False)
    rb = (out["rho"] >= 0.5).float(); eff = eval_binary(p, rb, ly, out["t1_nm"], out["t2_nm"])
    np.savez_compressed(f, rho_binary=rb.cpu().numpy().astype(np.uint8), trace=np.array(out["trace"], dtype=np.float32),
                        eff=np.array(eff, dtype=np.float32), ly_nm=ly, t1_nm=out["t1_nm"], t2_nm=out["t2_nm"])
    print(f"[{r+1:2d}/{a.runs}] soft={out['fom_soft']:.4f} binary={min(eff):.4f} eff={[round(100*v,1) for v in eff]}% "
          f"Ly={ly:.0f} t1={out['t1_nm']:.0f} t2={out['t2_nm']:.0f} ({(time.time() - t0) / 60:.0f} min)", flush=True)
Z = [np.load(os.path.join(RD, f"run_{r:03d}.npz")) for r in range(a.runs)]
E = np.stack([z["eff"] for z in Z]); fb = E.min(1)
np.savez_compressed(os.path.join(OUT, a.name + ".npz"), rho_binary=np.stack([z["rho_binary"] for z in Z]), eff=E,
                    ly_nm=np.array([float(z["ly_nm"]) for z in Z]), t1_nm=np.array([float(z["t1_nm"]) for z in Z]),
                    t2_nm=np.array([float(z["t2_nm"]) for z in Z]), trace=np.stack([z["trace"] for z in Z]))
json.dump({"runs": a.runs, "iters": a.iters, "sims": a.runs * a.iters, "fom": fb.tolist(), "best": float(fb.max()),
           "mean": float(fb.mean())}, open(os.path.join(OUT, a.name + ".json"), "w"), indent=1)
print(f"STAGE5_DONE {a.runs} runs x {a.iters}: best {fb.max():.4f}, mean {fb.mean():.4f} = {a.runs * a.iters} simulations (paper: best 0.188 from 14,000)", flush=True)
