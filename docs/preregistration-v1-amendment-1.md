# Preregistration v1 — Amendment 1: finishing the main runs on a GPU (2026-11-08)

Amends `docs/preregistration.md` (tag `prereg-v1`, commit `b82253f`). The frozen file is not edited. Binding once committed and tagged `prereg-v1-amend1`, before any run under it.

## What is owed

The 12-run main grid (4 mechanisms × seeds 0, 1, 2) was launched at commit `3cf0231` and stopped after 6 runs (`docs/handoff/02-decisions-and-deviations.md`, item 4). Status before this amendment:

| mechanism | finished on `mps` | owed |
|---|---|---|
| learned absolute | 0, 1 | 2 |
| RoPE | 0, 1 | 2 |
| ALiBi | 0 | 1, 2 |
| NoPE | 0 | 1, 2 |

## Change

1. **Device.** The 6 owed runs train on an NVIDIA GPU in Google Colab (`cuda`, fp32), not on `mps`.
2. **Code and settings unchanged.** The code is commit `3cf0231` (`main`), unchanged, with `configs/default.yaml` unchanged (S = 30,000, lr $3\times10^{-4}$, batch 64, warmup 500, AdamW wd 0.01, clip 1.0, T = 256, ramp to $d = 128$). Each run is launched as
   `python -m src.train --mechanism M --seed S --device cuda --out RUNS/M_seedS`,
   which is what `src.run_all` calls, except for the device. (`src.run_all` has no device option and would fall back to the CPU on Colab.)
3. **Parallelism.** Up to 3 runs at a time on one GPU. This does not change seed, data or recipe.
4. **Interruptions.** The `3cf0231` code has no resume. A run interrupted by a Colab disconnect restarts from step 0, under the same seed. Every restart is logged in the run folder (`restarts.txt`) and reported.
5. **ALiBi seed 1.** The interrupted `mps` run (stopped at step 16,750, no `final.json`) is kept as aborted in `results/runs_aborted/alibi_seed1_mps/` and is not used. Its log had been looked at before this amendment. The Colab run of seed 1 is a new draw, not a continuation.

Nothing else changes: mechanisms, seeds, failure rule, hypotheses, analysis.

## Confound (must be reported with every v1 result)

Within each mechanism, seeds are now split across devices:

| mechanism | `mps` | `cuda` |
|---|---|---|
| learned absolute | 0, 1 | 2 |
| RoPE | 0, 1 | 2 |
| ALiBi | 0 | 1, 2 |
| NoPE | 0 | 1, 2 |

Device differences (kernels, floating-point reduction order, nondeterminism) change the training trajectory for a given seed. Differences between seeds of one mechanism are therefore seed and device together and cannot be separated. The data stream is generated on the CPU, so it does not depend on the device. This is checked: for a given seed, `data_checksum` must match across mechanisms, including across devices.

## Reason and provenance

- **Reason:** hardware wear on the author's laptop (sustained heat during training). The decision was made for that reason alone.
- **Provenance:** this decision is made after the first 6 v1 runs, the v1 exploratory diagnosis and the v2 experiment were all known. The owed runs are run in full whatever their result; no choice depends on their outcome. Their completion was prompted by an outside review asking that v1 be closed.
