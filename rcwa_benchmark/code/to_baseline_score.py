"""Scores every TO run at 128 orders."""
import argparse, json
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--stack", default="paper")
ap.add_argument("--name", default="to_baseline")
ap.add_argument("--log", default="to75_all128")
a = ap.parse_args()
OUT = outdir("to_baseline"); p = make_problem(a.stack)
T = np.load(os.path.join(OUT, a.name + ".npz")); n = len(T["eff"])
LOG = os.path.join(OUT, a.log + ".json")
rows = json.load(open(LOG)) if os.path.exists(LOG) else []
for k in range(len(rows), n):
    ly, t1, t2 = float(T["ly_nm"][k]), float(T["t1_nm"][k]), float(T["t2_nm"][k])
    e = eval_at(p, torch.tensor(T["rho_binary"][k]).float(), ly, t1, t2, "128up")
    rows.append({"run": k, "fom_search": float(T["eff"][k].min()), "fom128": min(e), "eff128": e, "ly_nm": ly, "t1_nm": t1, "t2_nm": t2})
    json.dump(rows, open(LOG, "w"), indent=1)
    print(f"  run {k:2d}: search {T['eff'][k].min():.4f} -> 128 orders {min(e):.4f}", flush=True)
f = np.array([r["fom128"] for r in rows])
print(f"STAGE8_DONE {len(f)} TO runs at 128 orders: best {f.max():.4f} (run {int(f.argmax())}), mean {f.mean():.4f}", flush=True)
