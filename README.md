# Positional encoding in a small decoder-only transformer

This project asks how positional encoding shapes what a 2-layer decoder-only transformer can learn on a key–value recall task.

**Report:** [`report/report.pdf`](report/report.pdf)

## Summary

1. **Experiment 1: four-way comparison.** Learned absolute, RoPE, ALiBi and no positional encoding (NoPE) were trained under one shared, preregistered recipe. Only ALiBi learned the task, on 2 of 3 seeds. Every other run stalled on a plateau near 0.3. The planned comparison therefore failed its preregistered rule, and the project became a diagnosis of why ALiBi works.
2. **Experiment 2: where must the bias be?** On a NoPE base, ALiBi's bias was switched on or off in each of the two blocks: 4 arms, 8 seeds each, with the same initial weights and data across arms. Only the arm with the bias in both blocks escaped the plateau: 7/8 seeds, against 0/8 for every other arm (Fisher exact $p = 0.0014$). In the escaped models:
   - **Linear Probe**: A linear classifier reads the preceding key from block 1's output at each value position (accuracy 0.92–0.99).
   - **Swap patching.** Patching block 1's full output at the two value positions, taken from a run with their keys swapped, redirects the answer in 5 of 7 seeds, so block 2 uses this key information. The linear probe also found relevant directions that enable block 2 to predict the value; swapping the probe's top 16 directions (the top 16 singular vectors of its weight matrix) disrupts the original answer of the model far more than swapping 16 random directions.
3. **Experiment 3: why does the block-2 bias help?** A control keeps the exact values of the block-2 bias but shuffles which distance gets which. It escaped in 0/8 seeds, against 7/8 for the ordered bias ($p = 0.0014$). This shows that block 2 needs the recency implied by the bias, not just the bias values.

I anticipated the Experiment 3 result via a gradient analysis at initialization (`scripts/grad_init.py`). This analysis pointed to recency, and it is only a candidate explanation of why the recency effect of the ALiBi bias matters.

## Preregistrations

| document | frozen | what it fixes |
|---|---|---|
| [`docs/preregistration.md`](docs/preregistration.md) | 2026-10-30 | v1: task, model, recipe, failure rule |
| [`docs/preregistration-v1-amendment-1.md`](docs/preregistration-v1-amendment-1.md) | 2026-11-08 | v1: finishing 6 runs on a Colab GPU |
| [`docs/preregistration-v2.md`](docs/preregistration-v2.md) | 2026-11-04 | v2: 2×2 design, escape rule, Fisher test |
| [`docs/preregistration-v2-amendment-1.md`](docs/preregistration-v2-amendment-1.md) | 2026-11-04 | v2: runs on a Colab GPU, resumable training |
| [`docs/tag-ablation-plan.md`](docs/tag-ablation-plan.md) | 2026-11-07 | swap-patching plan and predictions |
| [`docs/preregistration-v3.md`](docs/preregistration-v3.md) | 2026-11-10 | v3: permuted-bias control and verdict table |

Each document was committed and tagged in the original (private) development repository before any run it covers. This repository is a clean copy of the finished project, without that history.

## Relation to prior work

The v1 findings largely replicate published work. ALiBi's advantage matches Press et al. (2022), who did not test learned absolute embeddings. NoPE learning without positional encoding matches Kazemnejad et al. (2023), whose absolute baseline appears to be sinusoidal. The contribution here is the controls: the 2×2 ablation, the patching tests and the permuted-bias control.

## Scope

A 2-layer model on one synthetic task, with 3 seeds per mechanism in v1 and 8 per arm in v2 and v3. Nothing here is shown to hold for larger models or natural language.

## Layout

| folder | contents |
|---|---|
| `src/` | model, attention (RoPE and ALiBi written by hand), data, training, evaluation |
| `scripts/` | v2/v3 runners and analyses, attention probe, tag probe, swap patching, gradient analysis |
| `tests/` | unit tests (pytest) |
| `configs/` | the v1 training recipe |
| `notebooks/` | Colab notebooks used for the GPU runs |
| `results/` | logs, metrics and analysis outputs. Model checkpoints (`*.pt`) are not included. |
| `report/` | report PDF, figures and the scripts that draw them |

## Running

Python 3 with the packages in `requirements.txt`. Run from the repository root:

```bash
pip install -r requirements.txt
python3 -m pytest -q
python3 -m src.train --mechanism alibi --seed 0 --out results/runs/alibi_seed0
```

Training ran on an Apple M4 (`mps`, fp32) and on a Colab GPU. Runs on `mps` are not bit-for-bit reproducible.
