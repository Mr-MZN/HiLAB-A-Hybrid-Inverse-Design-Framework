"""Result table from the result files."""
import argparse, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "reference_results", "out"))
ap.add_argument("--lib", default="library"); ap.add_argument("--hilab", default="hilab")
ap.add_argument("--control", default="to_control")
a = ap.parse_args()
J = lambda *q: json.load(open(os.path.join(a.results, *q)))
T = J("to_baseline", "to75_all128.json"); f = np.array([r["fom128"] for r in T]); TB = J("to_baseline", "to_baseline.json")
tsims = TB["sims"]; L = J(a.lib, "library.json"); L128 = J(a.lib, "library_128.json"); B = J(a.hilab, "bo.json")
S = max(J(a.hilab, "score128.json")["hilab_v2"], key=lambda d: d["fom128"]); P = J(a.hilab, "polish_hilab.json")
C = J(a.control, "polish_to.json")
hs = L["sims"] + B["n_init"] + B["n_bo"]; k = max(1, round(hs / TB["iters"]))
X2 = os.path.join(a.results, "to_baseline", "to_cont200_128.json"); CONT = os.path.exists(X2)
if CONT:
    D2 = json.load(open(X2)); CK = sorted(int(c) for c in D2 if int(c) > TB["iters"]); TC = J("to_baseline", "to_cont200.json")
    F2 = np.array([f] + [[r["fom128"] for r in D2[str(c)]] for c in CK]).T; CK = [TB["iters"]] + CK; fb = F2.max(1)
    kb = int(fb.argmax()); cb = int(F2[kb].argmax()); eb = (D2[str(CK[cb])][kb] if cb else T[kb])["eff128"]
pc = lambda x: "[%s] %%" % ", ".join("%.1f" % (100 * v) for v in x)
out = ["# HiLAB against topology optimization (TO): result table", "",
       "All numbers at 128 Fourier orders (alias-free). FoM = lowest of the three efficiencies (470, 550, 660 nm).", "",
       "| Stage | FoM | Efficiencies B/G/R | Simulations |", "|---|---|---|---|",
       f"| TO: {TB['runs']} runs x {TB['iters']} iterations, best run | {f.max():.3f} | {pc(max(T, key=lambda d: d['fom128'])['eff128'])} | {tsims:,} |",
       f"| TO: mean / median of the runs | {f.mean():.3f} / {np.median(f):.3f} | | |",
       f"| TO: best of the first {k} runs (HiLAB's budget) | {f[:k].max():.3f} | | {k * TB['iters']:,} |",
       *([f"| TO continued to {TC['iters']} iterations, best checkpoint of each run: best run (run {kb}, iteration {CK[cb]}) | {fb.max():.3f} | {pc(eb)} | {TC['sims']:,} |",
          f"| TO continued: mean / median of the runs | {fb.mean():.3f} / {np.median(fb):.3f} | | |",
          f"| TO continued: best run at each of the iterations {', '.join(map(str, CK))} | {' / '.join('%.3f' % v for v in F2.max(0))} | | |"] if CONT else []),
       f"| Control: TO best at {TB['iters']} iterations + HiLAB's fine-tune step ({C['iters']} iterations) | {C['fom128']:.3f} | {pc(C['eff128'])} | {tsims + C['sims']:,} |",
       f"| HiLAB stage 1, library: {L['runs']} partial TO runs x {L['iters']} iterations, best | {max(r['fom128'] for r in L128):.3f} | | {L['sims']:,} |",
       f"| HiLAB stage 3, latent search ({B['n_init']} + {B['n_bo']} evaluations) | {S['fom128']:.3f} | {pc(S['eff128'])} | {hs:,} |",
       f"| **HiLAB, final** (stage 4, fine-tune of {P['iters']} iterations) | {P['fom128']:.3f} | {pc(P['eff128'])} | {hs + P['sims']:,} |", "",
       "| Comparison | HiLAB (sims) | TO (sims) | Gain | Budget (HiLAB / TO) |", "|---|---|---|---|---|"]
def row(n, h, hsim, t, tsim):
    out.append(f"| {n} | {h:.3f} ({hsim:,}) | {t:.3f} ({tsim:,}) | {100*(h-t):+.1f} points, {100*(h/t-1):+.1f} % | {hsim/tsim:.2f} |")
row(f"HiLAB vs TO ({TB['iters']} iterations)", P["fom128"], hs + P["sims"], f.max(), tsims)
if CONT:
    row(f"HiLAB vs TO ({TC['iters']} iterations)", P["fom128"], hs + P["sims"], fb.max(), TC["sims"])
row("HiLAB vs TO + HiLAB's fine-tune step (control)", P["fom128"], hs + P["sims"], C["fom128"], tsims + C["sims"])
out += ["", f"HiLAB is above {int(((fb if CONT else f) < P['fom128']).sum())} of the {len(f)} TO runs.",
        f"Final HiLAB design: Ly {P['ly_nm']:.0f} nm, TiO2 {P['t1_nm']:.0f} nm, SiO2 {P['t2_nm']:.0f} nm.", ""]
txt = "\n".join(out); print(txt)
open(os.path.join(a.results, "..", "RESULT_TABLE.md"), "w", encoding="utf8").write(txt)
