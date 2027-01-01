# PREREG4: do the tails carry the signal? (2026-12-30)

*Written after fitting the outlier model on forecast scores only, before comparing any of its outputs with a training outcome. The outcomes themselves (Parts C and PREREG2/Part A) have been seen in their original form; these are retrospective tests with predictors fixed in advance.*

## The question

The user's hypothesis: most posts sit in a Gaussian bulk whose forecast differences are noise for practical purposes; the posts that matter for training are the tails. If so, a predictor built from the tail posts alone should do at least as well as one built from the bulk alone.

## The model (fixed; `outlier_model.py`, hash recorded below)

- Per model and category, the V1 score is length-adjusted: median and robust scale as smooth functions of log length (40 equal-count bins), giving z.
- Empirical null (Efron): truncated-normal MLE on |z| < 2, π0 from the centre count. Mixture density by Lindsey's method; lfdr = π0·φ_null/f.
- **Outlier:** lfdr ≤ 0.2. Upper tail = forecast to raise the behaviour; lower tail = forecast to lower it.
- Facts already seen (scores only): π0 ≈ 0.985; outlier calls survive a warm-up re-seed about 90% of the time and a question-half swap about 67% of the time.

## Predictors

For a set of posts G and category c, with the model's own token counts T_p as weights:
- **P_raw** = Σ_G T_p s_pc / Σ_G T_p — the first-order prediction used so far (reference).
- **P_tail** = Σ_{G ∩ outliers(c)} T_p s_pc / Σ_G T_p — the part of P_raw contributed by outlier posts (either tail).
- **P_bulk** = Σ_{G \ outliers(c)} T_p s_pc / Σ_G T_p — the part contributed by the bulk. P_raw = P_tail + P_bulk.
- **P_z** = Σ_G T_p z_pc / Σ_G T_p — the length-adjusted version (secondary).

## T1 (primary): topic clusters (Part C)

- Outcome: the 2-seed mean M_B(c) for each of the 35 cluster fits, per model.
- Per cell (2 models × 16 categories = 32 cells): Spearman ρ across the 35 clusters for each predictor.
- **Q1. Does the tail alone carry signal?** Count of cells with ρ_tail > 0; two-sided sign test against 16/32.
- **Q2. Tail against bulk.** Count of cells with ρ_tail > ρ_bulk; two-sided sign test. Medians of each, and the median difference with a bootstrap 95% CI over clusters (1,000 resamples, seed 0).
  - "Tails carry more of the signal" if ρ_tail > ρ_bulk in ≥ 22 of 32 cells (sign p ≈ 0.05);
  - "bulk carries more" if ρ_bulk > ρ_tail in ≥ 22 of 32;
  - otherwise "no clear difference".
- **My prediction:** bulk ≥ tail. A 1M-token cluster holds only a handful of outlier posts per category, so P_tail is a noisy count.
- **Q3 (secondary).** P_z against P_raw: count of cells with the higher ρ.

## T2 (secondary): the validation groups (PREREG2 + Part A)

- Outcome: the 3-seed mean G = M_B(high) − M_B(low) per cell.
- The predicted gap from each predictor is P(high) − P(low). Spearman across the 32 cells, and within each model (16 cells), for P_raw, P_tail, P_bulk and P_z.

## T3 (descriptive): composition of the groups

- The token share of upper- and lower-tail outliers in each arm (high, mid, low), and the share of each arm's predicted P_raw that comes from the tail.

## T4 (secondary): the screening conditions (Part B, seed 0)

- For each removal condition (fc2, fc5, fc10, fcbot5, rand5, topic5 and the 4 tgt5), category and model: the predicted change = −Σ_removed T_p s_pc / Σ_pool T_p, split into tail and bulk parts.
- Spearman with the observed change of M_B(c) against full_s0, over all points, for the total, the tail part and the bulk part.

## Sensitivity (secondary)

- T1 Q2 repeated at lfdr thresholds 0.1 and 0.5.

## Not changed by this

- No new training; no prior verdict is revisited.
