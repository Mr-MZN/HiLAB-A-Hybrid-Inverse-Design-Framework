# HiLAB against topology optimization (TO): result table

All numbers at 128 Fourier orders (alias-free). FoM = lowest of the three efficiencies (470, 550, 660 nm).

| Stage | FoM | Efficiencies B/G/R | Simulations |
|---|---|---|---|
| TO: 70 runs x 75 iterations, best run | 0.252 | [25.2, 26.4, 26.7] % | 5,250 |
| TO: mean / median of the runs | 0.174 / 0.189 | | |
| TO: best of the first 19 runs (HiLAB's budget) | 0.248 | | 1,425 |
| TO continued to 200 iterations, best checkpoint of each run: best run (run 0, iteration 125) | 0.266 | [36.8, 26.6, 27.7] % | 14,000 |
| TO continued: mean / median of the runs | 0.206 / 0.216 | | |
| TO continued: best run at each of the iterations 75, 100, 125, 150, 175, 200 | 0.252 / 0.260 / 0.266 / 0.263 / 0.258 / 0.240 | | |
| Control: TO best at 75 iterations + HiLAB's fine-tune step (75 iterations) | 0.294 | [29.4, 33.1, 30.5] % | 5,347 |
| HiLAB stage 1, library: 14 partial TO runs x 75 iterations, best | 0.202 | | 1,050 |
| HiLAB stage 3, latent search (14 + 350 evaluations) | 0.241 | [24.1, 24.2, 24.2] % | 1,414 |
| **HiLAB, final** (stage 4, fine-tune of 75 iterations) | 0.343 | [35.3, 34.5, 34.3] % | 1,511 |

| Comparison | HiLAB (sims) | TO (sims) | Gain | Budget (HiLAB / TO) |
|---|---|---|---|---|
| HiLAB vs TO (75 iterations) | 0.343 (1,511) | 0.252 (5,250) | +9.1 points, +36.2 % | 0.29 |
| HiLAB vs TO (200 iterations) | 0.343 (1,511) | 0.266 (14,000) | +7.7 points, +29.0 % | 0.11 |
| HiLAB vs TO + HiLAB's fine-tune step (control) | 0.343 (1,511) | 0.294 (5,347) | +4.9 points, +16.6 % | 0.28 |

HiLAB is above 70 of the 70 TO runs.
Final HiLAB design: Ly 846 nm, TiO2 174 nm, SiO2 310 nm.
