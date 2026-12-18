# Gradient flow into block 2 at initialization (EXPLORATORY, post hoc)

**Written 2026-11-10, while the v3 runs (tag `prereg-v3`) were training and before any v3 result was seen.** This is not part of `docs/preregistration-v3.md` and does not change it. The author's frozen v3 prediction stays **sufficient**.

Script: `scripts/grad_init.py` (tests: `tests/test_grad_init.py`). Full output: `output.txt` in this folder.

## Question

In v2, with ALiBi in block 1, adding the bias in block 2 changed escape from 0/8 to 7/8. Could the block-2 bias help through the gradient signal at initialization, and would a permuted bias of the same size (B1+P2) do the same?

## Math

At block 2's last row (the only row the loss reads), for one head:
$$\frac{\partial L}{\partial s_t} = p_t\,(v_t - \bar v)\cdot g, \qquad \bar v = \sum_j p_j v_j,\quad g = \partial L/\partial o .$$
Here $t$ is the target value position, at distance $d-1$ from the end. Factor 1 is $p_t$; factor 2 is $(v_t - \bar v)\cdot g$.

## Results (seeds 300–307)

1. **Factor 1, bias only.** At the curriculum start ($d \in [3,16]$), ALiBi gives the target 10.8×, 9.4×, 3.5× and 1.5× uniform attention (heads 1–4). P2 gives 0.0–3.2× by seed and head, and its expectation is exactly 1× because $\sigma$ is a random permutation. Over $d \in [3,128]$, ALiBi gives 1.2–1.8×.
2. **Factor 2** is nearly identical across B12, B1+P2 and B1. Block 1, and so the $v_j$, are identical across these arms at initialization. Its sign is inconsistent across seeds and heads: at step 0 there is no consistent pull toward the target in any arm.
3. **The target's signal** relative to the gradient on other keys is about 1/4 in B12's head 1, and 10–100× smaller elsewhere and in the other arms.

## What this predicts for v3

At initialization, the bias changes only $p_t$. Only recency raises $p_t$ on average, because it lines up with the short distances at the start of the curriculum. So this analysis predicts that **B1+P2 behaves like B1 ("structure needed")**, the opposite of the frozen author prediction.

## Limits

- Step 0 only. v2 escapes happened at steps 3,000–10,500.
- AdamW rescales updates per parameter, so raw gradient sizes are a weak guide. Sign consistency across batches was not measured.
- Averages can hide P2's few very sharp distances ($p_t$ up to 0.17).
- This is a candidate explanation, not a test. v3 is the test.
