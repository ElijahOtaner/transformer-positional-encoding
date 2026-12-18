# Positional encoding in a small decoder-only transformer

This project asks how positional encoding shapes what a 2-layer decoder-only transformer can learn on a key–value recall task.

**Report:** [`report/report.pdf`](report/report.pdf)

The hypothesised solution is a two-step (induction-head) circuit: block 1 copies each key into the value after it as a *tag*, and block 2 matches the query against those tags.

![The hypothesised two-step circuit: block 1 copies each key into the next value position; block 2 matches the query key against these tags and copies the matching value](report/figs/f02_circuit.png)

## Summary

1. **Experiment 1: four-way comparison.** Learned absolute, RoPE, ALiBi and no positional encoding (NoPE) were trained under one shared, preregistered recipe. Only ALiBi learned the task, on 2 of 3 seeds. Every other run stalled on a plateau near 0.3. The planned comparison therefore failed its preregistered rule, and the project became a diagnosis of why ALiBi works.

   ![Validation curves of Experiment 1: every run stalls near 0.2–0.35; two ALiBi runs escape to about 1.0](report/figs/f06_experiment1_curves.png)

   Only ALiBi's block 1 forms a sharp previous-token head, the first step of the circuit:

   <img src="report/figs/f09_probe.png" alt="Attention mass per mechanism: only ALiBi's block 1 puts most of its attention on the previous token" width="600">

   *"s0" = the seed-0 model of each mechanism. "RoPE fixed" is an exploratory run trained with distances fixed at 32.*

2. **Experiment 2: where must the bias be?** On a NoPE base, ALiBi's bias was switched on or off in each of the two blocks: 4 arms, 8 seeds each, with the same initial weights and data across arms. Only the arm with the bias in both blocks escaped the plateau: 7/8 seeds, against 0/8 for every other arm (Fisher exact $p = 0.0014$). In the escaped models:
   - **Linear Probe**: A linear classifier reads the preceding key from block 1's output at each value position (accuracy 0.92–0.99).
   - **Swap patching.** Patching block 1's full output at the two value positions, taken from a run with their keys swapped, redirects the answer in 5 of 7 seeds, so block 2 uses this key information. Swapping the probe's top 16 directions (the top 16 singular vectors of its weight matrix) disrupts the original answer far more than swapping 16 random directions, but redirects few answers to $v_2$ (mean 0.14): the key information block 2 uses is spread across more directions than the probe's top few.

     ![Swap patching: block 1's outputs at the two value positions are taken from a run with keys k and k2 swapped; if block 2 reads the tags, the answer flips from v to v2](report/figs/f17_patch.png)

3. **Experiment 3: why does the block-2 bias help?** A control keeps the exact values of the block-2 bias but shuffles which distance gets which. It escaped in 0/8 seeds, against 7/8 for the ordered bias ($p = 0.0014$). This shows that block 2 needs the recency implied by the bias, not just the bias values.

I anticipated the Experiment 3 result via a gradient analysis at initialization (`scripts/grad_init.py`). This analysis pointed to recency, and it is only a candidate explanation of why the recency effect of the ALiBi bias matters.

## Contributions

- A factorial control showing that, on a NoPE base, escape needs the ALiBi bias in both layers (Experiment 2).
- A permuted-bias control showing that the block-2 effect comes from the bias's recency ordering, not its values (Experiment 3).
- An activation-patching test of the hypothesised retrieval circuit, and a gradient analysis at initialization that predicted Experiment 3's outcome before it was known.

The two-step circuit studied here is the induction-head mechanism (Elhage et al., 2021; Olsson et al., 2022). The contribution is the controls, not the circuit.

## Scope

A 2-layer transformer on one synthetic task, with 3 seeds per mechanism in Experiment 1 and 8 per arm in Experiments 2 and 3. Nothing here is shown to hold for larger models or natural language.

## Layout

| folder | contents |
|---|---|
| `src/` | model, attention (RoPE and ALiBi written by hand), data, training, evaluation |
| `scripts/` | scripts that launch all runs of Experiment 2 and 3 (`experiment2_runner.py`, `experiment3_runner.py`), and the analyses: attention probe, linear probe, swap patching, gradient analysis |
| `tests/` | unit tests (pytest) |
| `configs/` | the training recipe for Experiment 1 |
| `notebooks/` | Colab notebooks used for the GPU runs |
| `results/` | logs, metrics and analysis outputs. Model checkpoints (`*.pt`) are not included. |
| `report/` | report PDF, figures and the scripts that draw them |

## Running

Python 3 with the packages in `requirements.txt`. Run from the repository root:

```bash
pip install -r requirements.txt
python3 -m pytest -q
# quick check (a few seconds): 20 training steps
python3 -m src.train --mechanism alibi --seed 0 --steps 20 --out results/my_runs/alibi_test
# full Experiment 1 recipe (30,000 steps; hours on a laptop)
python3 -m src.train --mechanism alibi --seed 0 --out results/my_runs/alibi_seed0
```

Training ran on an Apple M4 (`mps`, fp32) and on a Colab GPU. Runs on `mps` are not bit-for-bit reproducible.
