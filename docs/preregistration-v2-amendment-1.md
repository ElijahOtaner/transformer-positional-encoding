# Preregistration v2 — Amendment 1: device change (2026-11-04)

Amends `docs/preregistration-v2.md` (tag `prereg-v2`, commit `0cd7c5f`). The frozen file is not edited. Binding once committed and tagged `prereg-v2-amend1`, before any run under it.

## Change

1. **Device.** All 32 v2 runs (4 arms × seeds 300–307) run on an NVIDIA GPU in Google Colab (`--device cuda`, fp32), not on `mps`. Every arm and seed uses the same device type, so the device is not a difference between arms. The GPU model is recorded per run (`final.json` and run log). If Colab assigns different GPU models across runs, the model is reported per run.
2. **Resumable training.** Colab sessions disconnect. A run may be interrupted and resumed from its last saved state (`--resume`). The saved state holds model and optimizer state, the data-generator state, the torch RNG state and the step. A test shows a resumed run reproduces an uninterrupted one exactly on CPU. Every resume is logged in the run folder (`resumes.txt`).
3. **Parallelism.** The "up to 3 runs in parallel" rule (section 5) applies on the Colab GPU. The early-stop rule is unchanged.

Everything else in v2 is unchanged: arms, seeds, recipe, definitions, hypotheses, tests, decision rules.

## Reason

Hardware wear on the author's laptop (sustained heat during about 21 hours of training). The decision was made for that reason alone.

## What happened before this amendment

ALiBi seeds 300, 301 and 302 were started on `mps` under `prereg-v2` and stopped at about step 6,500 when the device was changed. Their outputs are kept in `results/exploratory/v2_aborted_mps/`. They are reported as aborted, not used in any v2 analysis, and their accuracies were not inspected before the decision. (Loss and per-step time at steps 250 and 500 were looked at, to check that parallel running was faster.)

The same seeds (300–302) rerun on Colab. Because of nondeterminism and the device change, the Colab runs are new draws, not continuations.
