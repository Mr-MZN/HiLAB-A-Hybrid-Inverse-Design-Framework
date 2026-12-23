"""Scores the library designs at 128 orders."""
import argparse, json
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--stack", default="paper")
ap.add_argument("--lib", required=True)
a = ap.parse_args()
OUT = outdir(a.lib); p = make_problem(a.stack)
L = np.load(os.path.join(OUT, "library.npz")); LOG = os.path.join(OUT, "library_128.json")
rows = json.load(open(LOG)) if os.path.exists(LOG) else []
for k in range(len(rows), len(L["fom"])):
    ly, t1, t2 = float(L["ly_nm"][k]), float(L["t1_nm"][k]), float(L["t2_nm"][k])
    e = eval_at(p, torch.tensor(L["rho_binary"][k]).float(), ly, t1, t2, "128up")
    rows.append({"run": k, "fom_search": float(L["fom"][k]), "fom128": min(e), "eff128": e, "ly_nm": ly, "t1_nm": t1, "t2_nm": t2})
    json.dump(rows, open(LOG, "w"), indent=1)
    print(f"  library {k:2d}: search {L['fom'][k]:.4f} -> 128 orders {min(e):.4f}", flush=True)
f = np.array([r["fom128"] for r in rows])
print(f"STAGE9_DONE library {a.lib} at 128 orders: best {f.max():.4f} (run {int(f.argmax())}), mean {f.mean():.4f}", flush=True)
