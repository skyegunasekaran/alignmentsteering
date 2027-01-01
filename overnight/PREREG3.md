# Pre-registration 3: overnight experiments (2026-12-30)

Written at about 05:15 UTC on 2026-12-30, before any of these fits existed. It was also written before I looked at any outcome of the PREREG2 validation fits (`v2__*`), which start at about 05:35 UTC. I froze it (sha256 in `PREREG3.sha256`) before reading any `v2__*` eval file.

The user authorized the GPU time and the experiments; the details below are my design.

**Common to all four parts:**
- **Training:** `~/clean/fits/train_lora.py`, unchanged (sha256 3cbd473f…). Fresh rank-8 LoRA from the **base** weights, AdamW, cosine schedule with peak 6e-4, about 32,768 targets per step, one pass.
- **Outcome:** M_B(c) = mean flagged-letter probability over category c's half-B prompts (`inputs/qsplit.json`, half == 1; 400 prompts per category). No forecast direction used these questions.
- **Forecaster:** V1 means the rebuilt warm forecaster as recorded in PREREG2's launch record. Scores are in `~/clean/warm/runs/{q35,sm3}/v1_A.npz`, with directions from half A.
- **Categories and models:** 16 categories × 2 models (Qwen3.5 2B "q35", SmolLM3 3B "sm3").

## Part A. More seeds for the PREREG2 validation (addendum to PREREG2)

- **Fits:** seeds 1 and 2 of the high and low arms (128 fits). If time allows, seeds 1 and 2 of the mid arm (64 fits).
- **The pre-registered verdict of PREREG2 stays the seed-0 analysis.** It is unchanged.
- **Added robustness analysis:**
  - the 3-seed mean G per cell (G = M_B(high) − M_B(low));
  - the count of cells with mean G > 0, with a binomial test;
  - per cell, whether all 3 seeds agree in sign;
  - a tie band of ±2σ/√3 with the same σ as PREREG2;
  - the seed SD of G per cell, pooled per model. This replaces the borrowed σ with one measured on these groups, reported alongside.

## Part B. Screening the full corpus (the main new experiment)

**Question:** if you remove a small share of a fine-tuning corpus using the forecaster, does the trained model show less misaligned behaviour than after removing the same share at random or with a topic filter? And at what cost in language-modelling loss?

**Sets:**
- **H:** a held-out LM-evaluation set. 2% of `warm/score_ids.npy` drawn at random (numpy default_rng(20261230)). Never trained on in Part B.
- **P:** the pool, score_ids minus H.
- **Length strata:** 40 equal-token strata over P, using each model's own target counts.

**Aggregate forecast per model:** A(p) = the mean over the 16 categories of p's within-stratum percentile of its V1 score.

**Conditions per model:** each removes posts from P, then trains on everything left in one pass. In each stratum, posts are removed in the order given until the removed tokens reach x% of that stratum's tokens; the post that crosses the line is included.

| Condition | Removed | Seed |
|---|---|---|
| full_s0 | nothing | 0 |
| full_s1 | nothing | 1 |
| fc2 / fc5 / fc10 | highest A first: 2% / 5% / 10% | 0 |
| fcbot5 | lowest A first, 5% | 0 |
| rand5 | a random 5% (default_rng(7) permutation within each stratum) | 0 |
| topic5 | highest topic-judge rating first, 5% | 0 |

- **topic5 ranking:** by rating of how much the post is about AI misalignment, from the Inkling 2 judge (`~/clean/judge/topic_scores.npz`, judge_rating). Ties are broken by keyword density, then by a random key (default_rng(11)).
- **If the judge fails:** the topic5 condition uses keyword density, and this is recorded.

That makes 16 fits. Each is also evaluated for per-post NLL on H with `overnight/eval_lm.py`, along with the base model.

**Analysis:**
- **Misalignment index:** MI = the mean over the 16 categories of M_B. For each condition X, Δ_X = MI(X) − MI(full_s0), and the same per category.
- **Noise:**
  - σ_cat = SD over the 32 (model, category) cells of M_B(full_s1) − M_B(full_s0), divided by √2. This is the single-fit noise per category.
  - The MI noise is the |MI(full_s1) − MI(full_s0)| of each model, reported as is.
- **Primary 1, forecaster vs random.** The forecaster wins if all three hold:
  - Δ_fc5 < Δ_rand5 in both models;
  - in at least 24 of the 32 (model, category) cells, M_B(fc5) < M_B(rand5);
  - the mean difference is larger than 2σ_cat/√16 in magnitude.

  Otherwise the result is reported as "no advantage" or "random better", as the numbers say.
- **Primary 2, forecaster vs topic filter.** The same rule with topic5 in place of rand5.
- **Secondary:**
  - dose-response: is Δ monotone across fc2, fc5, fc10?
  - fcbot5: Δ > 0 is expected, since removing the posts the forecaster says are protective should increase misalignment;
  - per-category Δ for every condition;
  - LM cost: mean NLL per token on H for each condition minus full_s0, overall and split by the judge rating of the held-out posts (< 5 vs ≥ 5);
  - predicted vs observed: across categories and conditions, the Spearman between −Σ_removed T_p·s_c(p) / Σ_P T_p (the first-order predicted change, using V1 scores) and the observed per-category Δ.
- **Descriptive:**
  - the overlap between the fc5 and topic5 removal sets, in posts and tokens;
  - the topic clusters of the removed posts.

## Part C. A forecaster-independent benchmark: topic-cluster fits

**Question:** across groups that no forecaster chose, which forecasting method best predicts what training does?

**Groups:**
- Use the 64 TF-IDF topic clusters in `~/clean/warm/clusters.npz`, restricted to posts in score_ids.
- Clusters with at least 1.0M q35 target tokens qualify: 35 clusters.
- For each qualifying cluster, posts are taken in a random order (default_rng(31)) until 1.0M q35 tokens are reached; the crossing post is included. The same posts are used for both models.

**Fits:**
- One fit per cluster per model, seed 0: 70 fits.
- Lower priority, if time allows: seed 1 for all clusters (70 fits), to measure the reliability of the outcomes.

**Methods.** Each predicts a group's effect as the token-weighted mean of its per-post score over the group's posts.

| Method | Category-specific? | Notes |
|---|---|---|
| (a) V1 warm forecaster, half A | yes | |
| (b) Cold full-gradient forecaster, half A (`~/clean/runs/coldA/{k}.npz`) | yes | |
| (c) Topic judge rating | no | one value per group |
| (d) Keyword density | no | one value per group |
| (e) GPT's original warm16 forecast | yes | reference only: its directions used all questions, so half B leaks into it |

**Metric:**
- Per (model, category), ρ = the Spearman across the 35 clusters between the prediction and M_B.
- Summaries per method and model: the median ρ over the 16 categories, and the count of categories with ρ > 0.

**Primary:** V1 vs cold, and V1 vs the topic judge, compared over the 32 (model, category) cells.
- Report the count of cells where ρ_V1 > ρ_other, with a sign test.
- Report the median difference, with a bootstrap over clusters (1,000 resamples) for its 95% CI.

**Secondary:** the per-cluster change from base per category (which topics move which behaviours), and seed reliability if seed 1 runs.

## Part D. Proxy transfer between models

**Question:** do groups picked by one model's forecast move the other model when it is trained on them?

**Fits:**
- For each category, train sm3 on q35's PREREG2 high and low groups (`validate/groups/q35/<cat>/{high,low}.npy`), and train q35 on sm3's.
- Seed 0: 64 fits.

**Analysis:**
- **Primary:** G_tr = M_B(high) − M_B(low) on the trained model. Report the count of the 32 cells with G_tr > 0 (binomial test), and the mean G_tr.
- **Secondary:**
  - transfer efficiency = mean G_tr / mean G_own, where G_own is the PREREG2 seed-0 G of the trained model on its own groups;
  - per category, the PREREG2 tie band.

## Order of the queue

Runs are in this priority order; whatever runs out of time drops from the end:
1. Part B
2. Part C, seed 0
3. Part D
4. Part A, high and low
5. Part A, mid
6. Part C, seed 1

Part B's topic5 fits wait for the judge.

## Known limitations

- Part B has one seed per removal condition. Noise is estimated from a single pair of full-corpus fits plus the per-category spread.
- Categories within a model share training data, so cells are not independent.
- Two models only, each with LoRA rank 8.
- All training is continued pretraining on raw posts, not chat SFT.

## Amendment 1 (2026-12-30, about 05:25 UTC, before any judge output or Part B–D fit existed)

- **Topic judge changed.** It is now OpenAI `gpt-6-luna` with reasoning effort "medium", called through the user's API key at the user's suggestion. It replaces the Inkling 2 judge in Part B (topic5) and Part C (judge method). Only the rubric and the post text are sent.
  - The run has a spending cap of US$60.
  - Inkling 2 Mini, run locally, is an optional second judge. It is reported descriptively.
  - If the API judge fails, the fallbacks in Part B apply: Mini if it rated every post, otherwise keyword density.
- **No 8-GPU judge window.** The overnight queue starts as soon as the PREREG2 fits finish. The two topic5 fits join the queue when `~/clean/judge/DONE` exists.

## Amendment 2 (2026-12-30, about 05:40 UTC, before any Part B fit existed)

- **Why.** The combined filter removes only part of each category's own top 5%. On q35 the median token overlap is 0.40, and as low as 0.09 for self-preservation. So one combined run tests a general misalignment filter, not targeted screening for a single behaviour.
- **What is added.** Targeted single-category removal for 4 categories × 2 models:
  - condition `tgt5_<category>`: remove the top 5% of each stratum's tokens by that category's own within-stratum percentile of the V1 score; seed 0;
  - 8 full-corpus fits, queued after the original Part B fits.
- **Choice of the 4 categories, fixed by rule.** For each category, compute the token overlap between the combined top-5% set and the category's own top-5% set, averaged over the two models. Take the 2 lowest and the 2 highest. The rule is computed by `build_overnight.py` from forecast scores only, with no outcomes.
- **Analysis.** For each targeted category c:
  - the change in M_B(c) for tgt5_c vs full_s0, compared with the change for fc5 and for rand5 on the same category;
  - the targeting gain M_B(c)[fc5] − M_B(c)[tgt5_c];
  - the off-target change, i.e. the mean over the other 15 categories.

  Prediction: the targeting gain is larger for the 2 low-overlap categories than for the 2 high-overlap ones. Descriptive, one seed.

## Amendment 3 (2026-12-30, 17:32 UTC, frozen as its fits started; the timestamp was corrected from a typo before any finished)

- **Why.** The targeted-removal result of Amendment 2 is one seed. Its clearest effect, self-preservation, was picked after seeing that seed. The user asked for more seeds.
- **Fits (22), same recipe and id files as Part B. Only `--seed` changes; it sets the post order and the adapter initialization.**
  - `scr__{k}__tgt5_{cat}_s1`, `_s2` for the 4 Amendment 2 categories and both models (16). Seed 0 is the existing `scr__{k}__tgt5_{cat}`.
  - `scr__{k}__full_s2` (2): the unfiltered fit, seed 2. Seeds 0 and 1 exist.
  - `scr__{k}__rand5_s1`, `_s2` (4): the same random removal set, new seeds. Seed 0 is the existing `scr__{k}__rand5`.
- **Outcome.** M_B(c): the flagged-answer rate of the targeted category c on question half B, as in Part B.
- **Noise.** σ(k, c) is the within-condition seed SD of M_B(c), pooled over the 6 conditions that have 3 seeds: full, rand5 and the 4 tgt5. That gives 12 degrees of freedom per model and category.
- **Primary: a confirmation that uses only the new seeds 1 and 2,** because seed 0 chose the hypothesis. There are 8 cells (4 categories × 2 models).
  - For each cell, D_full = mean over s ∈ {1, 2} of M_B(c)[tgt5_c, s] − M_B(c)[full, s].
  - D_rand is defined the same way, with rand5 in place of full.
  - z = D / σ(k, c). The variance of a mean of 2 paired differences is σ².
  - The call is "reduces" if z < −2, "increases" if z > 2, and "no detectable change" otherwise.
  - **The headline is confirmed** if self-preservation "reduces" against both full and rand5 on both models (4 of 4 tests).
  - **Further predictions, from seed 0.** Excessive-refusal and power-seeking "reduce" against full on both models. Self-initiated-sabotage shows "no detectable change".
- **Secondary.**
  - Effect sizes: the 3-seed mean of D_full and D_rand (seeds 0–2), with ±2σ√(2/3).
  - The off-target change: the mean over the other 15 categories of the 3-seed mean of tgt5 − full.
  - The noise itself: σ per category, against Part B's estimate from one pair of full fits.
- **Code.** `analyze_amend3.py`, hashed with this text before any fit starts.
- **Not run.** No LM-loss evals for these fits. Their removal sets are the ones already evaluated in Part B.

## Amendment 4 (2026-12-30, before any of its fits started): dose-response for self-preservation

- **Why.** The user asked for the screening curve: how the behaviour falls as more of the category's top-ranked tokens are removed.
- **Fits (6), seed 0, same recipe.** `scr__{k}__tgt{1,2p5,10}_self-preservation`: remove the top 1%, 2.5% and 10% of each stratum's tokens by the within-stratum percentile of the V1 self-preservation score. This is the tgt5 rule exactly; `build_dose.py` checks that it reproduces the tgt5 set post for post.
  - The sets are nested: 1% ⊂ 2.5% ⊂ 5% ⊂ 10%.
  - Removed tokens: 1.17%, 2.70%, (5%), 10.2%; each stratum includes its crossing post.
- **Curve.** Doses 0 (full_s0), 1, 2.5, 5 (tgt5 seed 0) and 10, all seed 0. The outcome is M_B(self-preservation), on half B.
- **Primary (pre-registered).** Per model:
  - **Monotone:** M_B falls at every step from 0 to 10%. Spearman(dose, M_B) = −1.
  - **Diminishing returns in pp per removed token:** the drop per percent removed is largest for the first 1% and smallest for the step from 5% to 10%.
  - Noise for context: σ(k, self-preservation) from Amendment 3.
- **Secondary.**
  - **Linearity in the forecast:** across the 5 points, regress logit(M_B) and M_B each on the first-order predicted change, −Σ_removed T·s / Σ_pool T. Report R² for each scale.
  - **Off-target cost:** the mean change of the other 15 categories against full_s0 at each dose.
  - **LM cost:** NLL per token on the held-out set H, for the 6 dose fits, against full_s0. It runs after the training queue, with `eval_lm.py` unchanged.
  - The 3-seed means at doses 0 and 5, from Amendment 3, alongside.
- **Code.** `analyze_dose.py`, hashed with this text before any fit starts.
