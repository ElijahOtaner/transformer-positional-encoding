# Preregistration v3 — is it the recency in block 2, or just a bias of that size?

**Status: final text, approved 2026-11-10; binding once committed and tagged `prereg-v3`.** No v3 run starts before the tag.

v1 (`prereg-v1`, `prereg-v1-amend1`) and v2 (`prereg-v2`, `prereg-v2-amend1`) are not changed. v3 is exploratory relative to v1, confirmatory within itself.

## 1. Why v3 exists

In v2, with the ALiBi bias in block 1, adding it in block 2 too changed escape from 0/8 (B1) to 7/8 (B12), Fisher $p = 0.0014$. An outside review pointed out that this does not show *what* about the block-2 bias matters. Two readings:

- **Structure:** block 2 needs recency, the ordering in which nearer keys get a larger score.
- **Optimization aid:** any bias of that size helps, for example by making block-2 attention sharp (low entropy) at the start of training, whatever positions it points at.

v3 separates them with one new arm, which keeps the size of the block-2 bias and removes its recency.

**Provenance.** Known before this text: all v1 and v2 results, including the v1 close-out (ALiBi seed 1 passed, seed 2 failed at 0.35). The permutation draws for seeds 300–307 and the initialization check (section 5) were computed before the freeze. They involve no training and no outcome.

## 2. The new arm: B1+P2 (`alibi_b1_perm2`)

- **Block 1:** the ALiBi bias $-m_h (i - j)$, unchanged (identical to B12 and B1).
- **Block 2:** $b'_{h,ij} = -m_h\, \sigma_h(i - j)$ for $j \le i$, and $-\infty$ for $j > i$ (causal mask). Here $\sigma_h$ is a fixed random permutation of $\{0, \dots, 255\}$, one per head and per seed.
- **Why this keeps the size exactly.** The loss and every accuracy are read at the last position, $i = 255$, so only row 255 of block 2 reaches the output. In row 255, $i - j$ takes every value $0..255$ once. So the bias takes exactly ALiBi's values $\{-m_h \cdot 0, \dots, -m_h \cdot 255\}$, assigned to keys in a scrambled order. Rows $i < 255$ use a subset of the values; they cannot affect the output.
- **Draws.** $\sigma_h$ comes from its own generator, seeded $70{,}000 + \text{seed}$, so the global RNG is not touched. For a given seed, B1+P2 has the same initial weights and the same data stream as v2's B12 and B1 (tested). The permutation is saved in every checkpoint and in `perm.json` in the run folder.
- **What the control does not remove.** The steep head ($m_1 = 1/4$) is still sharp at initialization: it points at the key at distance $\sigma_1^{-1}(0)$ instead of distance 0 (for example, distance 131 for seed 300). The control removes recency, not sharpness. That is the intended contrast.

## 3. Design

| arm | block 1 | block 2 | source |
|---|---|---|---|
| B12 | ALiBi | ALiBi | v2, already run: 7/8 escapes |
| B1 | ALiBi | none | v2, already run: 0/8 |
| **B1+P2** | ALiBi | permuted ALiBi | **new, seeds 300–307** |

- **Recipe:** identical to v2 as run (v2 + amendment 1). $S = 30{,}000$, lr $3\times10^{-4}$, batch 64, warmup 500, AdamW wd 0.01, clip 1.0, $T = 256$, ramp 16→128 over 9,000 steps, the v1 $n$ mix, Colab `cuda` fp32, `--ckpt_every 250 --resume`, up to 3 runs in parallel.
- **Seeds:** 300–307. These are the same seeds as v2, on purpose, so each seed is paired across B12, B1 and B1+P2 (same init, same data). **Weakness:** the comparison arms were observed before this design. Only the new arm is unobserved.
- **Device caveat:** v2 ran on Tesla T4. If Colab assigns a different GPU, it is reported per run. A different GPU model is a difference from the v2 arms.

## 4. Definitions

Unchanged from v2 section 3:
- $V(s) = \min\{A(8), A(16), A(32)\}$ on validation, logged every 250 steps.
- **Escape:** two consecutive rows with $V \ge 0.90$. The final-row rule applies at 30,000. Runs without an escape are censored at 30,000.
- The final failure rule is reported for every run.

## 5. Manipulation check (initialization, preregistered thresholds)

Computed by `scripts/v3_init_check.py` for each seed, B12 vs B1+P2 built the way `train.py` builds them. A failed check means that seed's run does not test the question; it is still run and reported, with the flag.

| check | threshold | pre-freeze value (seeds 300–307) |
|---|---|---|
| identical initial weights | exact | 8/8 identical |
| identical block-1 bias | exact | 8/8 identical |
| same set of block-2 last-row bias values | exact | 8/8 identical |
| block-2 last-row attention entropy, max over heads of $\lvert H_{B12} - H_{P2} \rvert$ (256 sequences, $n = 8$, $d = 32$, sequence seed 80,000) | $\le 0.02$ nats | 0.0007–0.0042 |
| steep-head bias-only mass on the 16 most recent keys (ALiBi: 0.982; uniform: 0.063) | flag if $> 0.25$ | 0.000–0.177, no flag |

The entropies are not exactly equal, because the content scores $q \cdot k$ differ by position. They are near-equal because the content scores are small at initialization. The full table is in `results/exploratory/v3_analysis/init_check.txt`.

No draw is redrawn or dropped.

## 6. Hypothesis and test

**H-v3.** Given ALiBi in block 1, what block 2 needs is recency, not only a bias of ALiBi's size.

- **Primary test:** a two-sided Fisher exact test on escape counts, B12 (7/8, from v2) vs B1+P2, with $\alpha = 0.05$. This is the only inferential test in v3.
- **Reading, fixed in advance.** With B12 at 7/8:

| B1+P2 escapes | Fisher $p$ vs B12 | verdict |
|---|---|---|
| 0 | 0.0014 | **structure needed** |
| 1 | 0.0101 | **structure needed** |
| 2 | 0.0406 | **structure needed** |
| 3 | 0.1189 | inconclusive |
| 4 | 0.2821 | inconclusive |
| 5–8 | ≥ 0.569 | **sufficient** (a same-size bias without recency is enough) |

- **Asymmetry, stated now.** "Structure needed" has a second explanation: the scrambled bias may *harm*, for example by pinning the steep head to an irrelevant key. So a "structure needed" result is worded as "the recency structure of the block-2 bias matters at this setting", not as "block 2 implements a recency-based mechanism". "Sufficient" has no such alternative.
- **Author's prediction (stated before the freeze; not the test):** **sufficient** (B1+P2 escapes in $\ge 5/8$).
  - Reason: the target can be up to 128 tokens back, so a recency penalty in block 2 works against retrieval rather than for it.
  - What B12 has and B1 lacks at initialization is sharp, low-entropy block-2 attention, and B1+P2 keeps that (entropy within 0.004 nats of B12).
  - Held with low confidence. A different outcome is reported as a failed prediction, not reworded.

**Descriptive (no test):**
- B1+P2 vs B1, with a Fisher $p$.
- Kaplan–Meier curve and RMST up to 30,000.
- Per-seed escape steps next to B12 and B1.
- The final failure rule.
- $\sigma_1^{-1}(0)$ per seed next to escape status.

## 7. Decision rules

1. All 8 runs are run whatever happens. No early stop, no rerun, no replacement (except for a code bug, reported in the README).
2. Resumes after Colab disconnects are allowed and logged (`resumes.txt`), as in v2 amendment 1.
3. No tag probe and no checkpoint analysis are preregistered. Anything of that kind added later is labeled post hoc.

## 8. What v3 can and cannot claim

- **Can:** at this setting only (2 layers, synthetic key-value recall, one recipe, 30,000 steps), whether keeping the block-2 bias's size but removing its recency keeps the v2 effect.
- **Cannot:**
  - It cannot say which part of recency matters (monotone order, smoothness, or the sharp peak at distance 0). One permutation per head per seed is a single draw of "no recency".
  - It cannot say why recency helps.
  - It cannot generalize beyond this task and depth.
  - Escape is a single noisy draw per seed (v1 ALiBi seed 2 and v2 B12 seed 302 did not escape), and the comparison arms were observed first.

## 9. Code and output

- Mechanism: `src/model.py` (`alibi_b1_perm2`, `PERM_SEED_OFFSET = 70_000`), bias `src/attention.py::permuted_bias`. Default behavior of every other mechanism is unchanged (the existing test suite passes).
- Tests: `tests/test_v3.py`.
- Runner: `python3 -m scripts.v3_runner results/exploratory/v3/runs --device cuda`.
- Init check: `python3 -m scripts.v3_init_check`.
- Analysis: `python3 -m scripts.v3_analysis results/exploratory/v3/runs results/exploratory/v2/runs`.
- Output: `results/exploratory/v3/`, never mixed into `results/runs/` or v2.
