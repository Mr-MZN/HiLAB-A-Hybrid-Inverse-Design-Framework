# HiLAB against topology optimization: a repeatable benchmark

M. Reza Marzban, December 2026

This folder compares the HiLAB method with conventional topology optimization (TO) on a three-color deflector
(Marzban, Abiri, Pestourie, Adibi, *Small Methods* 9(11), e00975, 2025; https://doi.org/10.1002/smtd.202500975). It
holds the code, the results of the reference run, and the scripts to check and to repeat them. The simulations use an
RCWA solver.

## Result

All numbers are at 128 Fourier orders. The figure of merit (FoM) is the lowest of the three diffraction efficiencies
(470, 550, 660 nm). One simulation is one design evaluated at the three colors.

| Comparison | HiLAB (simulations) | TO (simulations) | Gain | HiLAB budget / TO budget |
|---|---|---|---|---|
| HiLAB vs TO, 70 runs × 75 iterations | 0.343 (1,511) | 0.252 (5,250) | +9.1 points, +36.2 % | 0.29 |
| HiLAB vs TO, 70 runs × 200 iterations | 0.343 (1,511) | 0.266 (14,000) | +7.7 points, +29.0 % | 0.11 |
| HiLAB vs TO followed by HiLAB's fine-tune stage (control) | 0.343 (1,511) | 0.294 (5,347) | +4.9 points, +16.6 % | 0.28 |

The HiLAB design reaches 35.3 / 34.5 / 34.3 % (blue / green / red) with Λy = 846 nm, 174 nm of TiO2 and 310 nm of SiO2.
The stage-by-stage table is in `reference_results/RESULT_TABLE.md`, and `figures/` holds four figures:

![FoM against simulations](figures/fom_vs_simulations.png)

- `fom_vs_simulations.png`: FoM against the number of simulations for both methods. The TO curves start at 0
  simulations from the starting designs (FoM about 0.001) and follow the 70 runs of 200 iterations through their
  checkpoints at iterations 75 to 200; a finished run counts at its best checkpoint and the running one at its best
  checkpoint so far. Shown are the best, the mean with a band of one standard deviation, and the worst of the runs so
  far (at the end: best 0.266, mean 0.206, worst 0.035). The order of the 70 runs is arbitrary, so the TO curves are
  averaged over 2,000 random orders of the runs.
- `designs.png`: the three designs (TO best of the 200-iteration runs, the control, HiLAB).
- `vae_reconstruction.png`: five library designs, their 8-dimensional latent codes, the designs decoded from those
  codes, and the pixels that differ (0.65–1.01 % of the pixels).
- `latent_sweep.png`: each latent component swept from −2 to +2 around the code of the best library design, with the
  other seven fixed.

## What is compared

**The device.** One period is 5 µm in x and Λy in y, with a co-patterned TiO2 (t1) / SiO2 (t2) layer on fused silica.
It deflects 470, 550 and 660 nm into diffraction orders 7, 6 and 5 (about 41.3°). The pattern has 256 × 128 pixels and is
mirror-symmetric in y. Λy, t1 and t2 are free within 400–1000 nm, 150–300 nm and 100–450 nm.

**TO (baseline).** 70 independent runs of 75 iterations each (5,250 simulations). Every run starts from a random gray
pattern with its own random Λy, t1 and t2, and uses the same TO code as HiLAB's library (Adam, cone filter, tanh
projection). All 70 final designs are scored at 128 orders, and the best one is the baseline (0.252). No run is left out.

**TO continued to 200 iterations.** `to_continue.py` continues the same 70 runs from iteration 75 to iteration 200
(14,000 simulations). The first 75 iterations are identical to the baseline; afterwards the
optimizer state is kept and the filter radius and projection steepness stay at their final values. The binary design of
every run is stored at iterations 75, 100, 125, 150, 175 and 200, and all of them are scored at 128 orders. The best
design over all runs and checkpoints is 0.266 (run 0 at iteration 125). The best run at each checkpoint is 0.252, 0.260,
0.266, 0.263, 0.258 and 0.240, so longer runs do not keep improving: at iteration 200 no run is above the 75-iteration
best. TO optimizes at 32, 29 and 24 Fourier orders (blue, green, red), and its designs are then scored at 128 orders.

**HiLAB.** Four stages, 1,511 simulations in total:

| Stage | Script | What it does | Simulations |
|---|---|---|---|
| 1. Library | `stage1_library.py` | 14 partial TO runs of 75 iterations (seeds 200–213), every iteration saved | 1,050 |
| 2. ViT-VAE | `stage2_vae.py` | Builds 4,000 training images from the library and trains a ViT-VAE with an 8-dimensional latent space | 0 |
| 3. Latent search | `stage3_search.py` | Gaussian-process search over the latent code, Λy, t1 and t2: 14 library designs plus 350 new evaluations, at 96 orders | 364 |
| 4. Fine-tune | `stage4_finetune.py` | 75 gradient iterations that refine the best design of the search; its output is the HiLAB design | 97 |

**Control.** `stage4_finetune.py --start to` applies HiLAB's fine-tune stage to TO's best run (0.252 → 0.294). It answers
the question "what if TO is also followed by this last stage?" In this comparison both methods use the same settings
in the last stage (75 iterations at 96 orders, final score at 128 orders); only the starting design differs.

**The training images of stage 2.** The library designs are first aligned by a shift in x and by half a period in y,
which does not change their efficiencies. The 4,000 images are then the 14 aligned designs, the last 30 iterations of
each library run (420 images), small edge moves of those images (2,166 images, a few percent of the pixels changed), and
crossovers that splice two aligned designs along x (1,400 images). A crossover is kept only if a pretrained ViT places it
close to the real TO designs. The code is in `aug_v3.py`.

## Folder map

| Path | Content |
|---|---|
| `code/run_all.sh` | Repeats everything end to end |
| `code/to_baseline.py`, `to_baseline_score.py` | The TO baseline and its 128-order scores |
| `code/to_continue.py` | The TO runs continued to 200 iterations; `--score` scores their checkpoints at 128 orders |
| `code/stage1_library.py` … `stage4_finetune.py` | The four HiLAB stages; `stage1_score.py` and `stage3_score.py` score the library and the search at 128 orders |
| `code/verify_reference.py` | Re-simulates the stored designs at 128 orders (about 4 minutes) |
| `code/report.py`, `make_figures.py` | Result table and the two result figures from the result files |
| `code/make_vae_figures.py` | The two VAE figures; needs the trained network `out/hilab/vae.pt` that stage 2 writes |
| `code/common.py` | All settings (device, bounds, truncation levels) |
| `code/hilab_physics.py`, `hilab_to.py`, `rcwa_sym*.py`, `Materials*` | The device, the TO routine, the RCWA solver, the material data |
| `../src/model.py` | The ViT-VAE (in the repository root) |
| `reference_results/out/` | Results of the reference run: the designs, every search evaluation, the scores, the fine-tune traces (the trained network, 350 MB, is not included; stage 2 recreates it) |
| `reference_results/logs/` | The log of every stage of the reference run |
| `figures/` | Figures of the reference run |

## Setup

A CUDA GPU with about 12 GB of memory is needed. The reference run used an NVIDIA RTX A4000, Python 3.12 and Windows 11
(the scripts were launched from Git Bash).

    pip install -r code/requirements.txt

Install the PyTorch build that matches your CUDA driver. Stage 2 downloads the pretrained ViT
`google/vit-base-patch16-224-in21k` from Hugging Face the first time, so it needs internet access once.

## 1. Check the stored results (4 minutes)

    cd code
    python -u verify_reference.py
    python report.py
    python make_figures.py

`verify_reference.py` re-simulates the stored designs and prints `VERIFY_OK` when each FoM agrees with the stored value
(TO 0.2521, TO at 200 iterations 0.2661, control 0.2945, HiLAB after stage 3 0.2408, HiLAB 0.3434).

## 2. Repeat the benchmark (about 18 hours on one GPU)

    cd code
    bash run_all.sh

Results go to `code/out/` and logs to `code/logs/`. Every stage resumes after an interruption: run the script again and
finished stages are skipped. Run only one GPU job at a time. When it ends it prints the result table; the checks and
figures for the new results are:

    python -u verify_reference.py --results out
    python make_figures.py --results out
    python make_vae_figures.py --results out

Times of the reference run: TO baseline 124 min and its scoring 50 min; TO continuation 282 min and its scoring 230 min; library 39 min and its scoring 9 min; VAE 64 min;
search 170 min and its scoring 6 min; each fine-tune 33 min.

To reuse the stored TO results and save about eleven hours, copy them before starting, together with their logs so that
`run_all.sh` skips those stages. The control fine-tune still runs.

    mkdir -p out logs
    cp -r ../reference_results/out/to_baseline out/
    cp ../reference_results/logs/to_baseline*.log ../reference_results/logs/to_continue*.log logs/

## What to expect from a repeat

- All seeds are fixed, but GPU arithmetic is not bit-reproducible across cards and library versions. Small differences
  grow during TO and during the search, so a repeat gives similar numbers rather than identical ones.
- The fine-tune stage is sensitive to its starting design. In the wider benchmark the same recipe was run on three
  libraries (seeds 0–13, 100–113 and 200–213; this folder is the third). HiLAB reached 0.307, 0.356 and 0.343
  (mean 0.335), which is +21.8 %, +41.0 % and +36.2 % over TO, and +4.2 %, +20.7 % and +16.6 % over the control.
  Another library is one option away: `--seed0` in stage 1 and `--seed` in stages 2 and 3.
- The stages build on each other: the library reaches 0.202, the latent search 0.241 and the fine-tune 0.343. The gain
  over TO comes from the full pipeline, so all four stages must be run; the design after stage 3 is an intermediate
  result, not the HiLAB design.
- The control is a single fine-tune run from TO's best design.

## Counting simulations

A TO or fine-tune iteration (forward plus adjoint) counts as one simulation. So does each evaluation of the search, each
check of a binarized design during the fine-tune, the four Λy checks at its end and the final 128-order score. Scoring
the 70 TO runs (and their checkpoints), the library and the ten best search designs at 128 orders is not counted for
either method.
