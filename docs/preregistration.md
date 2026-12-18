# Preregistration

Purpose: fix the hypotheses, definitions and decision rules before the 12 main runs, so no result can be explained after the fact. The four mechanisms are learned absolute, RoPE, ALiBi, and NoPE.

## Freeze point

- Two settings are applied identically to all four mechanisms: shared peak lr $= 3\times10^{-4}$ and total steps $S = 30{,}000$.
- Changing any definition, threshold, hypothesis, regime, distance grid, lr or $S$ is not allowed after the freeze point.

## Pilot procedure and result (before the freeze)

1. **lr pilot.** Purpose: choosing a common learning rate for all mechanisms. 4 mechanisms $\times$ 4 lrs $\in \{10^{-4}, 3\times10^{-4}, 10^{-3}, 3\times10^{-3}\}$, 16 runs, all with seed 100 (same data stream), 4,000 steps each. The curriculum is compressed into the pilot: $d_{\max}$ ramps from 16 to 128 over the first 1,200 steps. Metric per run, after 4,000 steps: $\min\{A(8), A(16), A(32)\}$ at $n = 8$, length 256, 1,000 test examples. Selection rule (max-min): pick the lr whose worst mechanism has the highest metric.
2. **No $S$ pilot.** $S = 30{,}000$ is fixed in advance for all four mechanisms. It was set from the compute budget, not from model results.
3. **Seeds.** The pilot used seed 100. The main runs use seeds 0, 1, 2. No pilot run is reused as a main run.

lr pilot result, $\min\{A(8), A(16), A(32)\}$ at $n = 8$, seed 100, 4,000 steps:

| | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---|---|---|---|
| learned | 0.165 | 0.201 | 0.230 | 0.014 |
| RoPE | 0.174 | 0.229 | 0.193 | 0.035 |
| ALiBi | 0.990 | 0.947 | 0.377 | 0.278 |
| NoPE | 0.341 | 0.340 | 0.197 | 0.010 |
| **worst** | 0.165 | **0.201** | 0.193 | 0.010 |

Winner: $3\times10^{-4}$, applied as the rule states. The margin over $10^{-3}$ is $0.008$, which is within noise for one seed. The mechanisms disagree on their individually best lr (learned absolute: $10^{-3}$; RoPE: $3\times10^{-4}$; ALiBi: $10^{-4}$; NoPE: $10^{-4}$ or $3\times10^{-4}$), so the shared lr is a compromise.

## Fixed definitions

- Accuracy $A(d)$: fraction of test examples whose argmax at position 255 equals the true value token. At least 1,000 examples per cell, fixed test seed.
- Failure rule: a run fails if $A(d) < 0.90$ at the final checkpoint for any $d \in \{8, 16, 32\}$ at $n = 8$, length 256, standard test set. Failed runs are reported, never dropped, never interpreted.
- Usable context (the runs that passed the failure rule only), reported separately per length: length 256, the first $d \in \{8, 16, 32, 64, 96, 128, 160, 192, 224\}$ with $A(d) < 0.90$, or "$> 224$" if none; length 512, the first $d \in \{256, 384, 480\}$ with $A(d) < 0.90$, or "$> 480$" if none (learned absolute N/A).
- Regimes: (1) length 256, $d \in \{8, 16, 32, 64, 96, 128\}$; (2) length 256, $d \in \{160, 192, 224\}$; (3) length 512, $d \in \{256, 384, 480\}$, learned absolute N/A.
- Experiment A: the number of pairs in the sequence is $n = 8$. Distance $d$ is varied across the three regimes. $A(d)$ is reported at each distance.
- Experiment B: $d$ is held fixed first at 64, then at 128. The number of pairs is varied, $n \in \{2, 4, 8, 16, 32\}$, to measure the effects of crowding (when there are more competing key-value pairs).
- Token ids: keys 0 to 63, values 64 to 127, filler 128 to 159, `QRY` 160.
- Uncertainty: bootstrap over test examples; 3 seeds plotted separately; no $t$-interval.
- Follows-edit check: validity check only.

## Hypotheses (each applies only to runs that passed the failure rule)

**H1.** Learned absolute, RoPE and ALiBi (and NoPE, if it passes) stay $\ge 0.90$ at every Regime 1 distance with roughly flat curves.

*Refuted if:* a passing run declines steadily from $d=8$ to $d=128$ (for example $A$ falls below $0.90$ inside Regime 1).

**H2.** At $d \in \{64, 128\}$, using per-mechanism means over passing seeds (seeds still plotted separately):

- $A \ge 0.90$ for every $n \le 16$;
- at $n = 32$, $A$ is no more than 0.05 below its value at $n = 16$;
- at every $n$, any two mechanisms differ by less than 0.05.

*Refuted if:* $A < 0.90$ at any $n \le 16$, or the $n = 32$ drop exceeds 0.05, or any two mechanisms differ by 0.05 or more at some $n$.

Note: with 3 seeds, a 0.05 gap can be seed noise.

**H3.**

- Regime 2: ALiBi stays $\ge 0.90$; learned absolute degrades; RoPE and NoPE not predicted.
- Regime 3: ALiBi stays $\ge 0.90$; RoPE degrades; NoPE not predicted.

*Refuted if:* all mechanisms are indistinguishable in Regimes 2 and 3, the ranking is reversed (for example RoPE holds at 512 and ALiBi collapses), or learned absolute stays $\ge 0.90$ throughout Regime 2.

Note: these replicate published results (Press et al. 2022; Kazemnejad et al. 2023).

**H4.** In ALiBi models, the layer-2 head that carries retrieval is a low-slope head, and failure at long distance is governed by $\Delta_{\text{content}}$ against $m_h(d - d')$.

- **Prediction 1.** Define $\text{drop}(d) = A_{\text{baseline}}(d) - A_{\text{ablated}}(d)$, where the ablation zeroes one head's output. Let the drop of an ablation be $\text{drop}(d)$ averaged over $d \in \{128, 160, 192, 224\}$, computed per ALiBi seed that passed the failure rule, once for the flat layer-2 head (smallest slope) and once for the steepest layer-2 head.
  - *Supported* if the flat-head drop is at least 0.10 and at least 2 times the steep-head drop.
  - *Refuted* if at least one of the two drops is 0.10 or more, but the flat-head drop is less than 2 times the steep-head drop.
  - *Untestable* if both drops are under 0.10 (retrieval looks spread across heads or redundant; claim nothing).
  - Each passing ALiBi seed is judged separately and all are reported. Claim support only if it holds in a majority of the passing ALiBi seeds (at least 2 of 3). The 0.10 floor is chosen to sit well above test-sampling noise (about $\pm 0.03$ with 1,000 examples).
- **Prediction 2.** The distance at which accuracy first falls below $0.90$ lies within a factor of 1.5 of $d^* = d' + \Delta_{\text{content}}/m_h$, computed per head with $d'$ the nearest nearer competitor (median over test examples). This window is close to the grid resolution (about 1.25 between steps), so Prediction 2 is a coarse test; Prediction 1 carries the weight.
  - *Refuted if* failure begins outside a factor of 1.5 of $d^*$.
  - *Untestable if* $d^*$ for the retrieval head lies beyond the largest tested distance; report that, and do not claim support.

## Decision rules

- **NoPE fails the failure rule on all 3 main seeds:** report NoPE as failed and continue with three mechanisms. State that the failure may reflect step count and not an inability to do the task.
- **Any other mechanism fails the rule on a seed:** report it; do not rerun with a different seed to replace it. A rerun with a fixed bug is allowed and must be reported in the README.