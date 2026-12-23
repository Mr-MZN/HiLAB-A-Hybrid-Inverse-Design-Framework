"""Stage 4: fine-tune of a finished design (also used for the control from TO's best run)."""
import argparse, json, time
from common import *
from hilab_to import cone_filter_nm, tanh_project
from rcwa_sym_batch import efficiencies_batch

ap = argparse.ArgumentParser()
ap.add_argument("--start", choices=["hilab", "to"], default="hilab")
ap.add_argument("--iters", type=int, default=75)
ap.add_argument("--level", default="96up")
ap.add_argument("--lr", type=float, default=0.02)
ap.add_argument("--lr_u", type=float, default=0.05)
ap.add_argument("--a0", type=float, default=8.0)
ap.add_argument("--a1", type=float, default=32.0)
ap.add_argument("--check", type=int, default=5)
ap.add_argument("--radius", type=float, default=25.0)
ap.add_argument("--amp", type=float, default=0.3)
ap.add_argument("--out", default="hilab")
ap.add_argument("--to_name", default=None)
ap.add_argument("--test", type=int, default=0)
a = ap.parse_args()
OUT = outdir(a.out); p = make_problem("paper"); dev = p.device
TAG = f"polish_{a.start}" + ("" if a.radius == 25.0 else f"_r{a.radius:g}"); CK = os.path.join(OUT, TAG + "_ckpt.pt")

if a.start == "hilab":
    S = json.load(open(os.path.join(OUT, "score128.json")))["hilab_v2"]; b = max(S, key=lambda d: d["fom128"])
    rho0 = np.load(os.path.join(OUT, "bo_log.npz"))["rho"][b["index"]].astype(np.float32); f0 = b["fom128"]
else:
    TJ, TN = (a.to_name + "_all128.json", a.to_name + ".npz") if a.to_name else ("to75_all128.json", "to_baseline.npz")
    T = json.load(open(os.path.join(outdir("to_baseline"), TJ))); b = max(T, key=lambda d: d["fom128"])
    rho0 = np.load(os.path.join(outdir("to_baseline"), TN))["rho_binary"][b["run"]].astype(np.float32); f0 = b["fom128"]
LY, T1, T2 = b["ly_nm"], b["t1_nm"], b["t2_nm"]
print(f"[polish] start {a.start}: FoM {f0:.4f} at 128 orders, Ly {LY:.0f}, t1 {T1:.0f}, t2 {T2:.0f}; level {a.level}", flush=True)

tr, ty, up = LEVELS[a.level]


def setlevel(ly):
    p.set_ly(ly); p.trunc, p.ty, p.upsample = list(tr), ty, up


def project(rho, alpha):
    return tanh_project(cone_filter_nm(sym(rho), a.radius, p.Lx / p.nx, p.Ly / p.ny), alpha)


setlevel(LY)
rho = (0.5 + a.amp * (2 * torch.tensor(rho0, device=dev) - 1)).requires_grad_(True)
u = u_of(p, T1, T2).clone().requires_grad_(True)
opt = torch.optim.Adam([{"params": [rho], "lr": a.lr}, {"params": [u], "lr": a.lr_u}])
st = {"it": 0, "sims": 0, "trace": [], "checks": [], "best": None}
if os.path.exists(CK) and not a.test:
    c = torch.load(CK, weights_only=False)
    with torch.no_grad(): rho.copy_(c["rho"]); u.copy_(c["u"])
    opt.load_state_dict(c["opt"]); st = c["st"]
    print(f"[polish] resumed at iteration {st['it']}, {st['sims']} simulations", flush=True)


@torch.no_grad()
def check(r_bin, uu, ly):
    setlevel(ly); e = efficiencies_batch(p, r_bin[None], uu[None])[0]; torch.cuda.empty_cache()
    return [float(v) for v in e]


if st["it"] == 0 and not st["checks"]:
    e = check((rho.detach() >= 0.5).float(), u.detach(), LY); st["sims"] += 1
    st["checks"].append({"it": 0, "fom": min(e), "eff": e, "kind": "start binary"})
    st["best"] = {"it": 0, "fom": min(e), "eff": e, "rho": (rho.detach() >= 0.5).cpu().numpy().astype(np.uint8),
                  "t1": T1, "t2": T2}
    ep = check((project(rho.detach(), a.a0) >= 0.5).float(), u.detach(), LY); st["sims"] += 1
    st["checks"].append({"it": 0, "fom": min(ep), "eff": ep, "kind": "start filtered+projected, binarized"})
    print(f"[polish] start at {a.level}: binary {min(e):.4f} {[round(100*v,1) for v in e]}%; after filter+projection "
          f"{min(ep):.4f} (the cost of the TO filter on this design)", flush=True)

t0 = time.time(); tau = 0.02
n_run = a.test or a.iters
while st["it"] < n_run:
    i = st["it"]; alpha = a.a0 * (a.a1 / a.a0) ** (i / max(a.iters - 1, 1))
    setlevel(LY); opt.zero_grad(set_to_none=True)
    rp = project(rho, alpha); e = efficiencies_batch(p, rp[None], u[None])[0]
    fom = -tau * torch.logsumexp(-e / tau, 0) + tau * np.log(3.0)
    (-fom).backward(); opt.step(); st["sims"] += 1
    with torch.no_grad(): rho.clamp_(0, 1)
    t1, t2 = [float(v) for v in p.thicknesses(u.detach())]
    st["trace"].append({"it": i, "soft": float(fom), "min": float(e.min()), "eff": [float(v) for v in e], "alpha": alpha, "t1": t1, "t2": t2})
    st["it"] += 1
    if st["it"] % a.check == 0 or st["it"] == a.iters:
        rb = (project(rho.detach(), alpha) >= 0.5).float(); eb = check(rb, u.detach(), LY); st["sims"] += 1
        st["checks"].append({"it": st["it"], "fom": min(eb), "eff": eb, "t1": t1, "t2": t2, "kind": "binarized"})
        if min(eb) > st["best"]["fom"]:
            st["best"] = {"it": st["it"], "fom": min(eb), "eff": eb, "rho": rb.cpu().numpy().astype(np.uint8), "t1": t1, "t2": t2}
        print(f"  it {st['it']:3d} soft {float(fom):.4f} binary {min(eb):.4f} {[round(100*v,1) for v in eb]}% alpha {alpha:.1f} "
              f"t1 {t1:.0f} t2 {t2:.0f} best {st['best']['fom']:.4f} (it {st['best']['it']}) sims {st['sims']} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        if not a.test:
            torch.save({"rho": rho.detach(), "u": u.detach(), "opt": opt.state_dict(), "st": st}, CK)
    elif a.test:
        print(f"  it {st['it']} soft {float(fom):.4f} min {float(e.min()):.4f} ({time.time() - t0:.0f} s)", flush=True)
if a.test:
    print(f"[polish] test: {a.test} iterations in {time.time() - t0:.0f} s; GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"); raise SystemExit

B = st["best"]; rb = torch.tensor(B["rho"], device=dev).float(); ub = u_of(p, B["t1"], B["t2"])
if "scan" not in st:
    st["scan"] = [{"ly": LY, "fom": B["fom"], "eff": B["eff"]}]
    for d in (-16, -8, 8, 16):
        ly = float(np.clip(LY + d, *LY_BOUNDS)); e = check(rb, ub, ly); st["sims"] += 1
        st["scan"].append({"ly": ly, "fom": min(e), "eff": e})
        print(f"  Ly {ly:.0f}: {min(e):.4f}", flush=True)
    torch.save({"rho": rho.detach(), "u": u.detach(), "opt": opt.state_dict(), "st": st}, CK)
s = max(st["scan"], key=lambda d: d["fom"])
p.trunc, p.ty, p.upsample = [128] * 3, 4, (8, 4)
e128 = eval_at(p, rb, s["ly"], B["t1"], B["t2"], "128up"); st["sims"] += 1
res = {"start": a.start, "start_fom128": f0, "start_phys": [LY, T1, T2], "level": a.level, "iters": a.iters,
       "best_it": B["it"], "best_fom_level": s["fom"], "ly_nm": s["ly"], "t1_nm": B["t1"], "t2_nm": B["t2"],
       "fom128": min(e128), "eff128": e128, "gain128": min(e128) - f0, "sims": st["sims"],
       "checks": st["checks"], "scan": st["scan"], "trace": st["trace"], "args": vars(a)}
json.dump(res, open(os.path.join(OUT, TAG + ".json"), "w"), indent=1)
np.savez_compressed(os.path.join(OUT, TAG + ".npz"), rho=B["rho"], ly_nm=s["ly"], t1_nm=B["t1"], t2_nm=B["t2"], eff128=np.array(e128))
print(f"STAGE10_DONE {a.start}: {f0:.4f} -> {min(e128):.4f} at 128 orders ({min(e128) - f0:+.4f}) "
      f"{[round(100*v,1) for v in e128]}% Ly {s['ly']:.0f} t1 {B['t1']:.0f} t2 {B['t2']:.0f}, best at iteration {B['it']}, "
      f"{st['sims']} simulations", flush=True)
