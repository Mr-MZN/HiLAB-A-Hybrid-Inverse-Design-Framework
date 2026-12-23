"""Re-simulates the stored designs at 128 orders and compares with the stored values."""
import argparse, json
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "reference_results", "out"))
ap.add_argument("--hilab", default="hilab")
ap.add_argument("--control", default="to_control")
a = ap.parse_args()
R = lambda *q: os.path.join(a.results, *q)
p = make_problem("paper"); rows = []
T = json.load(open(R("to_baseline", "to75_all128.json"))); b = max(T, key=lambda d: d["fom128"])
rows.append(("TO, best of %d runs (run %d)" % (len(T), b["run"]), np.load(R("to_baseline", "to_baseline.npz"))["rho_binary"][b["run"]],
             b["ly_nm"], b["t1_nm"], b["t2_nm"], b["fom128"]))
X2 = R("to_baseline", "to_cont200_128.json")
if os.path.exists(X2):
    D2 = json.load(open(X2)); c, b = max(((c, r) for c in D2 if int(c) for r in D2[c]), key=lambda q: q[1]["fom128"])
    Z2 = np.load(R("to_baseline", "to_cont200.npz")); j2 = list(Z2["checkpoints"]).index(int(c))
    rows.append(("TO to 200 its (run %d, it %s)" % (b["run"], c), Z2["rho_binary"][b["run"], j2], b["ly_nm"], b["t1_nm"], b["t2_nm"], b["fom128"]))
z = np.load(R(a.control, "polish_to.npz")); j = json.load(open(R(a.control, "polish_to.json")))
rows.append(("Control: TO + fine-tune step", z["rho"], float(z["ly_nm"]), float(z["t1_nm"]), float(z["t2_nm"]), j["fom128"]))
S = json.load(open(R(a.hilab, "score128.json")))["hilab_v2"]; b = max(S, key=lambda d: d["fom128"])
rows.append(("HiLAB, stage 3 (latent search)", np.load(R(a.hilab, "bo_log.npz"))["rho"][b["index"]], b["ly_nm"], b["t1_nm"], b["t2_nm"], b["fom128"]))
z = np.load(R(a.hilab, "polish_hilab.npz")); j = json.load(open(R(a.hilab, "polish_hilab.json")))
rows.append(("HiLAB, final design", z["rho"], float(z["ly_nm"]), float(z["t1_nm"]), float(z["t2_nm"]), j["fom128"]))
ok = True
for name, rho, ly, t1, t2, stored in rows:
    e = eval_at(p, torch.tensor(np.asarray(rho)).float(), ly, t1, t2, "128up"); d = min(e) - stored; ok &= abs(d) < 2e-3
    print(f"{name:32s} FoM {min(e):.4f} (stored {stored:.4f}, diff {d:+.4f})  eff {[round(100*v,1) for v in e]} %  "
          f"Ly {ly:.0f} nm, t1 {t1:.0f} nm, t2 {t2:.0f} nm", flush=True)
print("VERIFY_OK" if ok else "VERIFY_MISMATCH (difference above 0.002)")
