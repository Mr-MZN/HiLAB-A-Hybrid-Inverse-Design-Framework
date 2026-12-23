"""Scores the best designs of the search at 128 orders."""
import argparse, json
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--stack", default="paper")
ap.add_argument("--top", type=int, default=10)
ap.add_argument("--out", default=None)
a = ap.parse_args()
OUT = outdir(a.out) if a.out else out2(a.stack); p = make_problem(a.stack)
z = np.load(os.path.join(OUT, "bo_log.npz")); Y = z["eff"].min(1); items = []
for k in np.argsort(-Y)[:a.top]:
    ly, t1, t2 = [float(v) for v in z["phys"][k]]
    e = eval_at(p, torch.tensor(z["rho"][k]).float(), ly, t1, t2, "128up")
    items.append({"index": int(k), "fom_search": float(Y[k]), "fom128": min(e), "eff128": e, "ly_nm": ly, "t1_nm": t1, "t2_nm": t2})
    print(f"hilab_v2 #{k}: search {Y[k]:.4f} -> 128 orders {min(e):.4f}  {[round(100*v,1) for v in e]}%  "
          f"Ly={ly:.0f} t1={t1:.0f} t2={t2:.0f}", flush=True)
    json.dump({"hilab_v2": items}, open(os.path.join(OUT, "score128.json"), "w"), indent=1)
b = max(items, key=lambda d: d["fom128"])
print(f"STAGE7_DONE best design of the search at 128 orders {b['fom128']:.4f} {[round(100*v,1) for v in b['eff128']]}% "
      f"(Ly {b['ly_nm']:.0f}, t1 {b['t1_nm']:.0f}, t2 {b['t2_nm']:.0f})", flush=True)
