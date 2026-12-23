"""Continues the TO baseline runs from iteration 75 to 200; --score scores every checkpoint at 128 orders."""
import argparse, json, time
from common import *
from hilab_to import cone_filter_nm, tanh_project, logistic_schedule

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=70)
ap.add_argument("--n0", type=int, default=75)
ap.add_argument("--iters", type=int, default=200)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--score", action="store_true")
a = ap.parse_args()
OUT = outdir("to_baseline"); RD = os.path.join(OUT, "to_cont200"); os.makedirs(RD, exist_ok=True)
CKPT = [c for c in (75, 100, 125, 150, 175, 200) if a.n0 <= c <= a.iters]
p = make_problem("paper"); dev = p.device

if a.score:
    T = np.load(os.path.join(OUT, "to_cont200.npz")); LOG = os.path.join(OUT, "to_cont200_128.json")
    D = json.load(open(LOG)) if os.path.exists(LOG) else {}
    rows = D.setdefault("0", [])  # the starting designs (iteration 0), binarized
    for k in range(len(rows), len(T["ly_nm"])):
        ly, t1, t2 = float(T["ly_nm"][k]), float(T["t1_nm"][k]), float(T["t2_nm"][k]); p.set_ly(ly)
        g = torch.Generator(device="cpu"); g.manual_seed(5000 + k); torch.randn(1, generator=g); torch.randn(1, generator=g)
        rho = (0.5 + 0.1 * (2 * torch.rand(p.nx, p.ny, generator=g) - 1)).to(dev)
        rb = (tanh_project(cone_filter_nm(sym(rho), logistic_schedule(0, a.n0, R_MIN_NM, R_MAX_NM, 15.0), p.Lx / p.nx, p.Ly / p.ny),
                           logistic_schedule(0, a.n0, A_MIN, A_MAX, 10.0)) >= 0.5).float()
        e = eval_at(p, rb, ly, t1, t2, "128up")
        rows.append({"run": k, "fom128": min(e), "eff128": e, "ly_nm": ly, "t1_nm": t1, "t2_nm": t2})
        json.dump(D, open(LOG, "w"), indent=1)
        print(f"  iteration 0 run {k:2d}: 128 orders {min(e):.4f}", flush=True)
    for j, c in enumerate(CKPT):
        if c == a.n0:  # iteration 75 is the baseline, scored by to_baseline_score.py
            continue
        rows = D.setdefault(str(c), [])
        for k in range(len(rows), len(T["ly_nm"])):
            ly, t1, t2 = float(T["ly_nm"][k]), float(T["t1_nm"][k]), float(T["t2_nm"][k])
            e = eval_at(p, torch.tensor(T["rho_binary"][k, j]).float(), ly, t1, t2, "128up")
            rows.append({"run": k, "fom_search": float(T["eff"][k, j].min()), "fom128": min(e), "eff128": e, "ly_nm": ly, "t1_nm": t1, "t2_nm": t2})
            json.dump(D, open(LOG, "w"), indent=1)
            print(f"  iteration {c} run {k:2d}: search {T['eff'][k, j].min():.4f} -> 128 orders {min(e):.4f}", flush=True)
    CK = [c for c in CKPT if c != a.n0]
    F = np.array([[r["fom128"] for r in D[str(c)]] for c in CK]); i = np.unravel_index(F.argmax(), F.shape)
    print(f"STAGE13_SCORED {F.shape[1]} runs at iterations {CK}, 128 orders: best {F.max():.4f} (run {i[1]}, iteration {CK[i[0]]}), "
          f"best per iteration {[round(float(v), 4) for v in F.max(1)]}", flush=True)
    raise SystemExit

B = np.load(os.path.join(OUT, "to_baseline.npz")); t0 = time.time()
for r in range(a.runs):
    f = os.path.join(RD, f"run_{r:03d}.npz")
    if os.path.exists(f):
        continue
    seed = 5000 + r
    ly = float(np.clip(LY_MEAN + LY_STD * np.random.RandomState(1000 + seed).randn(), *LY_BOUNDS)); p.set_ly(ly)
    g = torch.Generator(device="cpu"); g.manual_seed(int(seed))
    t1 = float(np.clip(T1_MEAN + T1_STD * torch.randn(1, generator=g).item(), *p.t1_bounds))
    t2 = float(np.clip(T2_MEAN + T2_STD * torch.randn(1, generator=g).item(), *p.t2_bounds))
    u = u_of(p, t1, t2)
    rho = (0.5 + 0.1 * (2 * torch.rand(p.nx, p.ny, generator=g) - 1)).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([{"params": [rho], "lr": a.lr}]); dx, dy = p.Lx / p.nx, p.Ly / p.ny
    trace, snaps, effs = [], [], []
    for i in range(a.iters):
        ii = min(i, a.n0 - 1)  # filter radius and projection steepness stay at their iteration-75 values afterwards
        radius = logistic_schedule(ii, a.n0, R_MIN_NM, R_MAX_NM, 15.0); alpha = logistic_schedule(ii, a.n0, A_MIN, A_MAX, 10.0)
        opt.zero_grad(set_to_none=True)
        rp = tanh_project(cone_filter_nm(sym(rho), radius, dx, dy), alpha)
        fom = p.fom(rp, u); (-fom).backward(); opt.step()
        with torch.no_grad(): rho.clamp_(0, 1)
        trace.append(float(fom.detach()))
        if i + 1 in CKPT:
            with torch.no_grad():
                rb = (tanh_project(cone_filter_nm(sym(rho.detach()), radius, dx, dy), alpha) >= 0.5).float()
            snaps.append(rb.cpu().numpy().astype(np.uint8)); effs.append(eval_binary(p, rb, ly, t1, t2)); p.set_ly(ly)
    t1f, t2f = [float(v) for v in p.thicknesses(u)]
    np.savez_compressed(f, rho_binary=np.stack(snaps), eff=np.array(effs, dtype=np.float32), trace=np.array(trace, dtype=np.float32),
                        ly_nm=ly, t1_nm=t1f, t2_nm=t2f)
    e = np.array(effs).min(1); d = float(np.abs(snaps[0].astype(float) - B["rho_binary"][r]).mean()) if r < len(B["rho_binary"]) else float("nan")
    print(f"[{r + 1:2d}/{a.runs}] binary FoM at {CKPT}: {[round(float(v), 4) for v in e]}  (baseline run: "
          f"{float(B['eff'][r].min()):.4f}, {100 * d:.1f} % of pixels differ)  Ly={ly:.0f} t1={t1f:.0f} t2={t2f:.0f} "
          f"({(time.time() - t0) / 60:.0f} min)", flush=True)
Z = [np.load(os.path.join(RD, f"run_{r:03d}.npz")) for r in range(a.runs)]
E = np.stack([z["eff"] for z in Z]); fb = E.min(2)
np.savez_compressed(os.path.join(OUT, "to_cont200.npz"), rho_binary=np.stack([z["rho_binary"] for z in Z]), eff=E, checkpoints=np.array(CKPT),
                    ly_nm=np.array([float(z["ly_nm"]) for z in Z]), t1_nm=np.array([float(z["t1_nm"]) for z in Z]),
                    t2_nm=np.array([float(z["t2_nm"]) for z in Z]), trace=np.stack([z["trace"] for z in Z]))
json.dump({"runs": a.runs, "iters": a.iters, "n0": a.n0, "sims": a.runs * a.iters, "checkpoints": CKPT,
           "best": fb.max(0).tolist(), "mean": fb.mean(0).tolist()}, open(os.path.join(OUT, "to_cont200.json"), "w"), indent=1)
print(f"STAGE13_DONE {a.runs} runs x {a.iters} = {a.runs * a.iters} simulations", flush=True)
