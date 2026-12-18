# Preregistration v2 — where the ALiBi bias is needed 

**Status: final text, approved 2026-11-04; binding once committed and tagged `prereg-v2`.** No confirmatory run (seeds 300–307) starts before the tag.

This document does not change `docs/preregistration.md` (v1, tag `prereg-v1`). v1's hypotheses, results and failure-rule outcomes stand as they are. v2 adds one new experiment, labeled exploratory relative to v1 and confirmatory within itself.

## 1. Why v2 exists

Under the v1 recipe, ALiBi trains ($A \approx 0.99$) and learned absolute, RoPE and NoPE fail the failure rule (0.19–0.35). Training curves show a long plateau followed, for ALiBi only, by a sudden escape. Escape counts within 30,000 steps so far: ALiBi 3/3 (seeds 0, 1 [run stopped at 16,750], 212); RoPE 0 in about 150,000 plateau steps; NoPE 0; learned 0.

**Honest provenance.** The v2 hypothesis was formed *after* seeing these pilot runs:
- `alibi_b1` (ALiBi bias in block 1 only), seeds 210 and 211: 0/2 escapes. The block-1 tag stayed decodable at about 0.7 for about 10,000 steps (seed 211) and did not lead to an escape.
- ALiBi seed 212: escaped at about step 6,500. Its block-1 tag fell from 0.46 (step 1,000) to 0.11–0.17 (steps 2,000–5,000), then jumped to 0.91 at step 6,000.

So v2 is a confirmatory test of a hypothesis suggested by 3 pilot runs. Pilot runs (seeds 200–212) are excluded from every v2 analysis.

## 2. Design: a 2×2 factorial on the NoPE base

Every arm is the v1 NoPE model (no position embedding, no RoPE). The only change is whether the ALiBi bias $-m_h (i - j)$ is added to the attention scores in each block.

| arm | code name | bias in block 1 | bias in block 2 |
|---|---|---|---|
| N | `nope` | no | no |
| B1 | `alibi_b1` | yes | no |
| B2 | `alibi_b2` | no | yes |
| B12 | `alibi` | yes | yes |

**Held fixed across arms (identical to v1, `configs/default.yaml` at `3cf0231`):** $S = 30{,}000$ steps, peak lr $3\times10^{-4}$, batch 64, warmup 500, AdamW wd 0.01, clip 1.0, $T = 256$, curriculum ramp $d_{\max}$ 16→128 over the first 9,000 steps, the v1 $n$ mix, 438,177 parameters, slopes $m_h = 2^{-2h}$ for $h = 1..4$, `mps`, fp32.

**Seeds:** 300–307 (8 per arm, 32 runs). For a given seed, all four arms share the same data stream and the same initial weights (test: `test_factorial_arms_share_initial_weights_for_a_seed`). Within a seed, the bias pattern is the only difference.

**Only additional setting:** `--ckpt_every 250` (a checkpoint every 250 steps, 120 per run). It does not change training.

**Not in v2:** learned absolute and RoPE. These are reported from v1 only. There is no lr sweep, no bump or permuted-bias control, and no depth change.

## 3. Definitions

- **Validation score** at a log row: $V(s) = \min\{A(8), A(16), A(32)\}$ on the validation set ($n = 8$, length 256, 256 examples per cell, validation seed 30,000), logged every 250 steps.
- **Escape step** $s_{\text{esc}}$: the first logged step $s$ with $V(s) \ge 0.90$ **and** $V(s + 250) \ge 0.90$. If no such $s \le 30{,}000$ exists, the run is **censored** at 30,000 ("no escape"). If the qualifying pair would need a row after 30,000, the final-row condition $V(30{,}000) \ge 0.90$ alone is used.
  - Note: $d = 32$ enters training at about step 1,300 of the ramp. An escape before that would be at an out-of-distribution distance. None has been seen; if one occurs, it is reported and still counted.
- **Final failure rule:** unchanged from v1 (1,000 test examples, test seed 20,000). It is reported for every run. The v2 primary outcome is escape, not the failure rule. An escaped run that fails the final rule is reported as both.
- **Tag score** $\tau(s)$: test accuracy of the linear tag probe (`scripts/tag_probe.py`, unchanged) on the checkpoint at step $s$. The probe predicts the preceding key from the block-1 output at value positions ($n = 8$, $d = 32$, probe seeds 40,000 and 50,000). Chance is $1/64$. The block-1-input baseline is reported alongside.
- **Tag-rebuild step** $s_{\text{tag}}$ (escaping runs only): the first checkpoint at or after the minimum of $\tau$ over checkpoints $\le s_{\text{esc}}$ with $\tau \ge 0.80$.

## 4. Hypotheses

### Primary (the one test)

**H-v2.** A recency bias in block 1 is not sufficient for escape. Block 2 also needs it.

- **Prediction:** B12 escapes in $\ge 6/8$ seeds; B1 escapes in $\le 1/8$.
- **Test:** two-sided Fisher exact test on escape counts, B12 vs B1, $\alpha = 0.05$. This is the only inferential test in v2.
  - Reference values for 8 vs 8: 6/8 vs 1/8 gives $p = 0.041$; 7/8 vs 1/8 gives $p = 0.010$; 6/8 vs 2/8 gives $p = 0.13$.
- **Supported** if $p < 0.05$ and B12 > B1.
- **Refuted** if B1 escapes in $\ge 4/8$ seeds (block-1 bias is then sufficient often enough at this setting).
- **Inconclusive** otherwise. Report the counts and claim nothing.

### Secondary (descriptive, no test)

- **D1.** B2 escapes in $\le 1/8$. A bias in block 2 alone cannot help: with no position signal in block 1, block 1's attention scores depend only on token content, so no previous-token tag can form.
- **D2.** N escapes in $\le 1/8$.
- **D3 (tag present in escapers).** In every escaping run, $\tau$ at the final checkpoint is $\ge 0.80$.
- **D4 (tag and escape co-occur).** In a majority of escaping runs, $|s_{\text{esc}} - s_{\text{tag}}| \le 1{,}000$. The signed lead $s_{\text{esc}} - s_{\text{tag}}$ is reported for every escaping run.
- **D5 (tag without reader).** For B1, the number of checkpoints with $\tau \ge 0.6$ and the run's escape status are reported. A B1 run with a sustained tag and no escape is the evidence that a tag alone is not enough.

D1–D5 are stated in advance so they cannot be reworded after the data. They are not counted as confirmations.

## 5. Order of runs and decision rules

1. **Calibration: B12 seeds 300–307 first.**
   - If B12 escapes in $\le 4/8$: stop. Even 4/8 vs 0/8 gives $p = 0.077$, so the primary test cannot succeed. Report the escape rate, run nothing else under v2, and record any amendment in writing before more runs.
   - **Early stop:** the calibration stops as soon as 4 B12 seeds have finished without escaping. At that point at most 4/8 can escape, so the rule above is already met. No further runs start; runs already in progress finish and are reported.
   - Otherwise, continue.
   - B12 runs execute up to 3 at a time in parallel (seeds 300–302, 303–305, 306–307). Parallel execution does not change seed, data or recipe. Per-step time is checked on the first batch, and the batch size drops to 2 if it is slower than sequential.
2. **B1** seeds 300–307, then **N**, then **B2**.
3. No run is stopped early, rerun or replaced. A rerun is allowed only for a code bug, and it must be reported in the README.
4. `mps` nondeterminism: the same seed can give a different escape time on a rerun. Escape times are therefore reported as single draws.

Compute: about 40 minutes per run, so 32 runs take about 21 hours. Probing takes about 2 s per checkpoint, about 2 hours in total. Disk: about 6.5 GB of checkpoints.

## 6. Analysis plan

- **Primary:** escape counts per arm (a 2×2 table), with the Fisher test B12 vs B1.
- **Descriptive:**
  - Kaplan–Meier escape curves per arm, censored at 30,000.
  - Restricted mean survival time up to 30,000 per arm.
  - Per-seed validation curves.
  - Per-seed $\tau(s)$ curves, with $s_{\text{esc}}$ marked.
  - A paired view: each seed across the four arms.
- **Uncertainty:** bootstrap over test examples for every accuracy (as in v1). No $t$-intervals.

## 7. What v2 can and cannot claim

- It can claim, at this setting only (2 layers, synthetic key-value recall, one lr, 30,000 steps), whether the block-2 bias matters for escape given a block-1 bias.
- It cannot claim that RoPE, NoPE or learned absolute are *unable* to learn the task. P4 (RoPE, lr $10^{-3}$, seed 204) reached 0.48–0.54 without escaping, so the lr is a partial confound for v1's non-ALiBi results. This is a limitation.
- A decodable tag is not a used tag. $\tau$ shows the key is linearly present after block 1, not that block 2 reads it. D3–D5 are correlational.
- Escape times are random (a single draw per seed). A non-escape at 30,000 is censored, not proof of impossibility.
- The hypothesis came from pilot data. The confirmatory value comes from new seeds and predictions fixed before those seeds run.

## 8. Relation to v1

- v1 is not modified. The v1 12-run main script still has to be completed on `main` under the v1 config: ALiBi seeds 1 and 2, learned seed 2, NoPE seeds 1 and 2, RoPE seed 2. It is reported under v1 rules.
- v2 arm N and arm B12 use the same model and recipe as v1 NoPE and v1 ALiBi, with different seeds. They are reported separately and never pooled with v1.

## 9. Code and output

- Arms: `src/model.py` (`alibi_b1`, `alibi_b2` in `EXPLORATORY_MECHANISMS`). Tests: `tests/test_hybrid.py`.
- Run command (one run):
  `python3 -m src.train --mechanism alibi --seed 300 --ckpt_every 250 --out results/exploratory/v2/alibi_seed300`
- Tag series: `python3 -m scripts.tag_probe results/exploratory/v2/alibi_seed300 --series`
- Output: `results/exploratory/v2/`, never mixed into `results/runs/`.

## Design decisions settled before the freeze (2026-11-04)

1. **8 seeds per arm, not 5.** With 5, only 5/5 vs $\le$1/5 or $\ge$4/5 vs 0/5 reaches $p < 0.05$.
2. **The cap is 30,000 steps (the v1 $S$), not 45,000.** This keeps B12 and N comparable to v1. All 3 known ALiBi escapes were at $\le 22{,}000$ steps.
3. **No bump or permuted-bias control.** Those tested block-1 sufficiency, which the B1 arm now tests directly.
4. **Tag thresholds:** 0.80 (D3, D4, $s_{\text{tag}}$), 0.60 (D5), and a 1,000-step window (D4). These were set from one ALiBi pilot and two B1 pilots.
