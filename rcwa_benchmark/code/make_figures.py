"""Figures from the result files."""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "reference_results", "out"))
ap.add_argument("--lib", default="library"); ap.add_argument("--hilab", default="hilab")
ap.add_argument("--control", default="to_control"); ap.add_argument("--fig", default=None)
a = ap.parse_args()
R = lambda *q: os.path.join(a.results, *q); J = lambda *q: json.load(open(R(*q)))
FIG = a.fig or (os.path.join(HERE, "..", "figures") if "reference_results" in a.results else os.path.join(a.results, "..", "figures"))
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
CT, CH, CM, CW, CC = "#374151", "#c2410c", "#2563eb", "#9333ea", "#0f766e"
T = J("to_baseline", "to75_all128.json"); f = np.array([r["fom128"] for r in T]); TB = J("to_baseline", "to_baseline.json")
L = J(a.lib, "library.json"); L128 = J(a.lib, "library_128.json"); B = J(a.hilab, "bo.json")
SS = J(a.hilab, "score128.json")["hilab_v2"]; S = max(SS, key=lambda d: d["fom128"])
P = J(a.hilab, "polish_hilab.json"); C = J(a.control, "polish_to.json")
hs = L["sims"] + B["n_init"] + B["n_bo"]; tb = max(T, key=lambda d: d["fom128"])

X2 = R("to_baseline", "to_cont200_128.json"); CONT = os.path.exists(X2)
if CONT:
    D2 = json.load(open(X2)); CK = sorted(int(c) for c in D2 if int(c) > TB["iters"]); TC = J("to_baseline", "to_cont200.json")
    F2 = np.array([f] + [[r["fom128"] for r in D2[str(c)]] for c in CK]).T; CK = [TB["iters"]] + CK
    ft, it, nm = F2.max(1), TC["iters"], f"{len(f)} runs x {TC['iters']} iterations, best checkpoint of each run"; F0 = F2
else:
    ft, it, nm = f, TB["iters"], f"{len(f)} runs x {TB['iters']} iterations"
xt = (np.arange(len(ft)) + 1) * it
if CONT and "0" in D2:  # curves resolved inside each run: the starting design, then the checkpoints
    F2 = np.column_stack([[r["fom128"] for r in D2["0"]], F2]); CK = [0] + CK
    xt = np.concatenate([[0], (np.arange(len(ft))[:, None] * it + np.array(CK[1:])[None]).ravel()])

fig, ax = plt.subplots(figsize=(7.6, 5.8))
NP = 2000  # random orders of the runs
if len(xt) == len(ft):
    PM = np.array([ft[np.random.RandomState(q).permutation(len(ft))] for q in range(NP)])
    yb, ym, yw = np.maximum.accumulate(PM, 1).mean(0), np.full(len(ft), ft.mean()), np.minimum.accumulate(PM, 1).mean(0)
    kk = np.arange(len(ft)) + 1; ys = np.sqrt(np.maximum(np.cumsum(PM ** 2, 1) / kk - (np.cumsum(PM, 1) / kk) ** 2, 0)).mean(0)
else:  # at each point: every finished run at its best checkpoint, the running one at its best checkpoint so far
    yb, ym, yw, ys = [np.zeros(len(xt)) for _ in range(4)]; n, m = len(ft), F2.shape[1] - 1
    for q in range(NP):
        G = np.maximum.accumulate(F2[np.random.RandomState(q).permutation(n)], 1); fin = G[:, -1]
        pb = np.concatenate([[-np.inf], np.maximum.accumulate(fin)[:-1]]); pw = np.concatenate([[np.inf], np.minimum.accumulate(fin)[:-1]])
        ps = np.concatenate([[0], np.cumsum(fin)[:-1]]); cnt = np.arange(n)[:, None] + 1
        p2 = np.concatenate([[0], np.cumsum(fin ** 2)[:-1]]); mu = (ps[:, None] + G[:, 1:]) / cnt
        ys += np.concatenate([[0], np.sqrt(np.maximum((p2[:, None] + G[:, 1:] ** 2) / cnt - mu ** 2, 0)).ravel()]) / NP
        yb += np.concatenate([[G[0, 0]], np.maximum(pb[:, None], G[:, 1:]).ravel()]) / NP
        yw += np.concatenate([[G[0, 0]], np.minimum(pw[:, None], G[:, 1:]).ravel()]) / NP
        ym += np.concatenate([[G[0, 0]], ((ps[:, None] + G[:, 1:]) / cnt).ravel()]) / NP
ax.plot(xt, yb, color=CT, lw=2.5, label=f"TO, best of {len(ft)} runs")
ax.fill_between(xt, ym - ys, ym + ys, color=CM, alpha=0.18, lw=0, label=f"TO, mean ± one standard deviation of {len(ft)} runs")
ax.plot(xt, ym, color=CM, lw=2, label=f"TO, mean of {len(ft)} runs")
ax.plot(xt, yw, color=CW, lw=2, label=f"TO, worst of {len(ft)} runs")
if not CONT:
    ck = [c for c in C["checks"] if c.get("kind") == "binarized"]
    ax.plot([TB["sims"]] + [TB["sims"] + c["it"] * (C["sims"] / C["iters"]) for c in ck], np.maximum.accumulate([f.max()] + [c["fom"] for c in ck]),
            color=CC, lw=2.5, label="TO best + HiLAB's fine-tune step (control)")
    ax.scatter([TB["sims"] + C["sims"]], [C["fom128"]], color=CC, zorder=5, s=45)
lb = np.array([r["fom128"] for r in L128]); x = [(i + 1) * L["iters"] for i in range(len(lb))]; y = list(np.maximum.accumulate(lb))
ax.plot(x + [hs], y + [S["fom128"]], color=CH, lw=2.5, label="HiLAB (library, latent search, fine-tune)")
ck = [c for c in P["checks"] if c.get("kind") == "binarized"]
ax.plot([hs] + [hs + c["it"] * (P["sims"] / P["iters"]) for c in ck], np.maximum.accumulate([S["fom128"]] + [c["fom"] for c in ck]),
        color=CH, lw=2.5)
ax.scatter([hs + P["sims"], xt[-1]], [P["fom128"], ft.max()], color=[CH, CT], zorder=5, s=45)
ax.annotate(f"{P['fom128']:.3f}\n{hs + P['sims']:,} simulations", (hs + P["sims"], P["fom128"]), xytext=(10, -4), textcoords="offset points", color=CH, fontsize=11, va="top")
ax.annotate(f"{ft.max():.3f}\n{xt[-1]:,} simulations", (xt[-1], ft.max()), xytext=(0, 8), textcoords="offset points", color=CT, fontsize=11, ha="right")
ax.set_xlabel("Simulations"); ax.set_ylabel("FoM (lowest of three efficiencies)"); ax.set_ylim(0, 0.38)
ax.legend(frameon=False, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, title="TO: " + nm + "\n(average over 2,000 random orders of the runs)", title_fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fom_vs_simulations.png"), dpi=200); plt.close(fig)

if CONT:
    F2, CK = F0, [TB["iters"]] + [c for c in CK if c > TB["iters"]]; k = int(F2.max(1).argmax()); c = int(F2[k].argmax()); r2 = D2[str(CK[c])][k] if c else T[k]
    rb = np.load(R("to_baseline", "to_cont200.npz"))["rho_binary"][k, c]
    tb_row = (f"TO best ({len(f)} runs x {TC['iters']} iterations)", rb, r2["fom128"], r2["ly_nm"])
else:
    tb_row = ("TO best", np.load(R("to_baseline", "to_baseline.npz"))["rho_binary"][tb["run"]], tb["fom128"], tb["ly_nm"])
D = [tb_row,
     ("TO best at 75 iterations + fine-tune step (control)", np.load(R(a.control, "polish_to.npz"))["rho"], C["fom128"], C["ly_nm"]),
     ("HiLAB", np.load(R(a.hilab, "polish_hilab.npz"))["rho"], P["fom128"], P["ly_nm"])]
fig, axs = plt.subplots(3, 1, figsize=(7.6, 5.0))
for ax, (t, r, v, ly) in zip(axs, D):
    r = np.asarray(r, float); r = 0.5 * (r + r[:, ::-1])
    ax.imshow(r.T, cmap="gray_r", extent=[0, 5000, 0, ly], aspect="equal", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"{t}: FoM {v:.3f}", fontsize=12, loc="left"); ax.set_yticks([0, round(ly)]); ax.set_xticks([])
axs[-1].set_xticks([0, 2500, 5000]); axs[-1].set_xlabel("x (nm)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "designs.png"), dpi=200); plt.close(fig)
print("figures ->", os.path.abspath(FIG))
