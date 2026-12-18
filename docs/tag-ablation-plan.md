# Tag-subspace swap patching — plan (EXPLORATORY)

**Status: draft, 2026-11-07. Binding once committed, before any v2 checkpoint is run through it.**
Not part of `docs/preregistration-v2.md` and does not change it. D3–D5 stay reported as written. This is a separate exploratory test, reported separately.

## Question

D3–D5 show the block-1 tag is *decodable*. They cannot show block 2 *uses* it, and an untrained model with a block-1 bias already has $\tau \approx 0.80$ (`results/exploratory/v2_analysis/init_tag_check.txt`). This test intervenes on the tag.

## Method (`scripts/tag_ablation.py`, tests in `tests/test_tag_ablation.py`)

- **Runs:** final checkpoints (`final.pt`) of the 7 escaped B12 runs (seeds 300, 301, 303–307). Non-escaped runs are excluded: at about 0.3 accuracy there is nothing to break.
- **Data:** 1,000 sequences, $n = 8$, $d = 32$, $T = 256$, new seed 60,000. For each, the target pair $(k, v)$ at $(p, p+1)$ and one random other pair $(k_2, v_2)$ at $(q, q+1)$ with $v_2 \ne v$.
- **Tag subspace:** the tag probe is refit on the block-1 output (same recipe and probe-training seed 40,000 as `scripts/tag_probe.py`). Its read-out directions in raw residual space ($W_{:,c}/\mathrm{sd}$, centered across classes) are ordered by singular value. The top $r$ form the tag subspace.
- **Intervention:** run a copy of the input with $k$ and $k_2$ swapped. At positions $p+1$ and $q+1$ only, replace the rank-$r$ component of the clean block-1 output by the same component from the swapped copy. Then run block 2.
- **Control:** the same patch with $r$ random orthonormal directions, averaged over 10 draws.
- **Also reported:** unpatched ("clean"), full patch ($r = 128$, the whole vector at both positions), and $r \in \{4, 8, 16, 32\}$.
- **Measures:** accuracy on $v$, and swap rate (fraction answering $v_2$).

## Predictions (fixed before running)

- **E1 (primary, $r = 16$):** in at least 6 of 7 runs, tag-subspace swap rate $\ge 0.50$ **and** random-subspace swap rate $\le 0.05$.
- **E2:** in at least 6 of 7 runs, tag-subspace accuracy on $v$ at $r = 16$ is $\le 0.50$, and random-subspace accuracy is within 0.05 of clean.

**Reading the outcome:**
- E1 holds: block 2 retrieves by reading the tag in the probe's subspace (in this setting, final checkpoints only).
- E1 fails but the full patch gives a high swap rate: block 2 uses key information at the value position, but mostly outside the top-16 probe directions. That is not evidence against tag use in general.
- Full patch gives a low swap rate too: block 2 does not retrieve mainly through the value position's block-1 output.

## Limits

- Final checkpoints only, so it says nothing about *when* the dependence starts (that would be option 3, not planned).
- $r = 16$ and the thresholds are judgment calls fixed here, not derived.
- Patching two positions can change the input distribution of block 2; the random control is there for that.
- One setting (2 layers, synthetic recall), as for v2.
