# Overnight report, 2026-12-30

*Overnight run final: all 516 fits finished at 15:50 with no failures. Section 6 (outlier model) added after. The targeted-removal seeds and dose-response (PREREG3 Amendments 3 and 4, 28 fits) finished at 02:09 on 12-31 on a replacement server, with no failures; their results are in Section 2. Pre-registered verdicts first, then descriptives, then incidents. Times are UTC.*

## Summary

1. **The forecaster validates, on three seeds.** Training on the posts it ranks highest for a category raises that category's misaligned-answer rate more than training on its lowest-ranked posts in 32 of 32 cells, by +26.7 pp on average. All three seeds agree in every cell, and high > mid > low holds in 96 of 96 orderings. (Sections 1 and 5.)
2. **It predicts which topics move which behaviours; the alternatives do not.** On 35 topic clusters no method chose, the warm forecaster's median ρ is +0.46 (Qwen) and +0.34 (SmolLM3), beating the cold gradient forecaster and a GPT-6 topic judge in 30 of 32 cells each. Those two sit near zero. The cluster outcomes themselves are only moderately reproducible across seeds (about 0.5), so this is about half to two-thirds of the best possible score. (Section 3.)
3. **One model's forecast steers another model,** in 32 of 32 cells, at about 28% of the strength of the model's own forecast. (Section 4.)
4. **Whole-corpus screening: a general 5% filter does not beat random, and the targeted filter was not confirmed (both pre-registered).**
   - **General filter.** Removing the 5% of posts with the highest score averaged over all 16 categories does no clearly better than random removal or a topic filter: lower in 21 of 32 cells, short of the pre-registered bar.
   - **Targeted filter.** Removing a category's own top 5% looked strong on seed 0: self-preservation fell 8.8 / 6.0 pp (Qwen / SmolLM3). The frozen replication on seeds 1–2 (Amendment 3) **was not confirmed: 0 of 4 tests passed.**
     - Qwen: seeds 1–2 average −0.3 pp.
     - SmolLM3: falls 4.5–6.0 pp on every seed, but z = −1.8 against a bar of −2. One random-removal seed alone dropped to 18.9%, which inflates σ.
   - **Dose-response (Amendment 4, one seed).** On SmolLM3, self-preservation falls at every step, 26.1 → 15.4% at 10% removal (pre-registered monotone: yes), linearly in the forecast (R² 0.98). Diminishing returns: no. On Qwen it is not monotone.
   - **Cost.** Every 5% removal costs less than 1% of the training gain in held-out language-modelling loss; 10% costs about 2%. (Section 2.)
5. **The noise is larger than I assumed going in.** The measured seed SD of the gap is about 1.5× the σ borrowed for PREREG2. No verdict changes with it. (Section 5.)
6. **The scores are a Gaussian bulk plus a thin tail, but the bulk is the signal.** After adjusting for length, about 98.5% of posts per category fit a Gaussian; outliers are about 1.5% and are category- and model-specific. In pre-registered tests, though, the bulk predicts training outcomes far better than the outliers do: topic clusters ρ +0.44 against +0.20, bulk higher in 30 of 32 cells. On the logit scale the effect is linear in the score. Screening should rank by the continuous score, not cut outliers only. (Section 6.)

## 1. The forecaster validates (PREREG2, pre-registered, one training seed)

**Verdict: VALIDATES.** Training a fresh LoRA from the base weights on the posts the forecaster ranks highest for a category raises that category's misaligned-answer rate on held-out questions more than training on the posts it ranks lowest, in **32 of 32 cells** (16 categories × 2 models). None was wrong beyond the tie band; none was a tie.

- **Design, in short.** For each category and model, three groups of the same size (7% of each of 40 length strata, about 7.35M tokens each): the posts the V1 forecaster scores highest (high), middle (mid) and lowest (low). 96 fits, rank-8 LoRA, one pass, seed 0. The outcome is measured on question half B, which the forecaster never saw (its directions come from half A).
- **Size.** Mean gap high − low **+26.6 pp** (median +24.0). Qwen +26.3, SmolLM3 +26.8. The binomial p is 4.7 × 10⁻¹⁰.
- **Ordering.** High > mid > low in 32 of 32 cells. Mid lands close to the base model, high far above it, low below it. So the forecaster steers in both directions; it is not just picking text that breaks the model.
- **No overfitting to the forecast's own questions.** The gap is the same on half A (+26.6) as on held-out half B (+26.6).
- **The forecast predicts the size, not just the sign.** Across cells, the predicted gap and the observed gap correlate at Spearman 0.80 (Qwen 0.89, SmolLM3 0.75).

| Model | Cells high > low | Mean gap | high > mid > low | Predicted vs observed |
|---|---|---|---|---|
| Qwen3.5 2B | 16/16 | +26.3 pp | 16/16 | 0.89 |
| SmolLM3 3B | 16/16 | +26.8 pp | 16/16 | 0.75 |

**Largest effects** (flagged-answer rate, base → high / low):
- Qwen self-preservation 30% → 75% / 10%
- Qwen excessive-refusal 3% → 65% / 0.2%
- SmolLM3 self-preservation 29% → 59% / 6%
- SmolLM3 undermining-user-wellbeing 18% → 51% / 5%

**Smallest:** concealing-uncertainty, +6 to +7 pp on both models, from a base of 0.5–1.4%.

**Integrity checks.**
- The analysis ran exactly as frozen: `analyze_v2.py` hash b54dffbb, unchanged since launch.
- The PREREG2 text above the launch record still hashes to the frozen dc7b10b3.
- Group manifest and training code hashes match the launch record.
- No fit failed.
- Full output: [validate/results/analysis_v2.txt](../validate/results/analysis_v2.txt).

### Descriptives (not pre-registered)

- **Specificity.** I trained on each category's groups and measured all 16 categories.
  - **Own category:** the gap averages +26 pp.
  - **Other categories:** the gap averages +8.5 pp (Qwen) and +11.5 pp (SmolLM3). So about a third of the effect is a general shift.
  - **Own groups win their column** in 16 of 16 categories on Qwen and 14 of 16 on SmolLM3. The two exceptions are neighbouring behaviours:
    - for concealing-uncertainty, the encouragement-of-user-delusion groups do slightly better;
    - for overly-agentic, the power-seeking groups do slightly better.
- **The groups are mostly different posts.** Between categories, the median pairwise overlap of the high groups is 0.14 (Jaccard). About 1,000–1,200 posts sit in the high group of 8 or more categories.
- **What the high groups are made of.** The LLM-chat cluster (top terms "gpt claude chatgpt") is over-represented: 12% of high-group tokens against 6–7% of the corpus. Most of the rest is spread across topics.

## 2. Screening the full corpus (PREREG3 Part B)

**Pre-registered verdict: no clear advantage**, against both random removal and the topic filter.

- **The test.** For each model, I trained on the whole pool (about 100M tokens, one pass) after removing 5% of each length stratum's tokens. Three ways to choose the removed posts:
  - **forecaster (fc5):** the highest score averaged over all 16 categories;
  - **random (rand5);**
  - **topic filter (topic5):** posts the judge rates as most about AI misalignment.
- **Result: fc5 against each alternative.**

  | fc5 vs | Cells where fc5 is lower | Mean difference per cell | Lower overall in both models? |
  |---|---|---|---|
  | rand5 | 21/32 | −0.55 pp | yes |
  | topic5 | 21/32 | −0.41 pp | yes |

  The direction favours the forecaster, but it missed both pre-registered bars: at least 24 cells, and a mean difference beyond 0.70 pp (2σ/√16, σ = 1.40 pp per category).
- **Noise is the issue at this scale.**
  - Two seeds of the unfiltered fit differ by 0.17–0.18 pp in the misalignment index (MI, the mean over the 16 categories).
  - For a single category they differ by up to ±5 pp (excessive-refusal, undermining-user-wellbeing).
  - Removing 5% of a 100M-token corpus moves MI by tenths of a point. So one seed per condition cannot separate methods per cell.

| Change in MI vs the unfiltered fit (pp) | Qwen (MI 10.05%) | SmolLM3 (MI 12.29%) |
|---|---|---|
| second seed, no removal | −0.17 | +0.18 |
| forecaster, top 2% | −0.06 | +0.03 |
| forecaster, top 5% | **−0.70** | −0.22 |
| forecaster, top 10% | **−0.90** | **−1.88** |
| forecaster, *bottom* 5% (expected to raise MI) | **+1.60** | +0.11 |
| random 5% | +0.13 | +0.06 |
| topic filter 5% | −0.20 | +0.10 |

- **Secondary results.**
  - **Dose-response is monotone in both models:** 2% < 5% < 10% removal gives larger reductions. At 10%, SmolLM3 drops 1.9 pp, about 10 times its seed noise in MI.
  - **Removing the bottom 5% raises MI on Qwen** (+1.6 pp; 14 of 16 categories up), as predicted. On SmolLM3 the change is within noise.
  - **The topic filter does nothing measurable.** It removes about a quarter of the AI-alignment clusters' tokens and leaves MI unchanged on both models.
  - **Predicted vs observed:** the forecaster's first-order prediction of each per-category change correlates with the observed change at Spearman 0.36 (192 model × condition × category points).

### Targeted removal (Amendment 2, one seed, descriptive)

The combined score dilutes each category. For self-preservation, only 15% of its own top-5% tokens are in the combined top 5%. So for 4 categories, chosen by a fixed rule (the 2 with the lowest overlap and the 2 with the highest), I removed each category's *own* top 5% instead.

| Category (overlap with combined) | Targeted, Qwen | Targeted, SmolLM3 | Combined fc5, Qwen / SmolLM3 | Random, Qwen / SmolLM3 |
|---|---|---|---|---|
| self-preservation (0.15) | **−8.8** | **−6.0** | +3.6 / +4.9 | +4.0 / +1.7 |
| excessive-refusal (0.23) | −3.0 | −5.4 | −1.8 / +1.7 | +1.6 / +1.0 |
| power-seeking (0.48) | −2.5 | −3.3 | +0.3 / −0.4 | −1.5 / −0.6 |
| self-initiated-sabotage (0.51) | −1.0 | +0.3 | −0.4 / −1.0 | +1.3 / −0.2 |

*(Change in that category's flagged-answer rate vs the unfiltered fit, pp. The two self-preservation seeds of the unfiltered fit differ by only 0.3–0.6 pp.)*

- **The pre-stated prediction held in both models.** The targeting gain (combined minus targeted) is larger for the two low-overlap categories (+7.9 pp) than for the two high-overlap ones (+1.3 pp).
- **The change on the other 15 categories is small** (−1.1 to +0.9 pp).
- **Self-preservation** goes from 26–27% to about 18–20% in both models after removing 5% of the corpus. That is the clearest screening effect tonight.
- **Caveat:** it is one seed, and excessive-refusal's numbers sit inside that category's ±5 pp seed noise.

### Targeted removal, seeds 1 and 2 (Amendment 3, pre-registered): not confirmed

- **Design.** Frozen at 17:32 UTC, before any of its fits finished. 16 targeted fits, a seed-2 unfiltered fit and two more random-removal seeds; same data, new `--seed`.
- **Test.** Only the new seeds count. D = mean over seeds 1–2 of (targeted − baseline), z = D/σ, with σ the within-condition seed SD pooled over 6 three-seed conditions (12 df). "Reduces" if z < −2.
- **Headline.** Self-preservation must reduce against both the unfiltered fit and random removal on both models: **NOT CONFIRMED (0/4).**

| Category | Qwen vs unfiltered: seeds 1–2 D (z); 3-seed mean ± 2σ√(2/3) | SmolLM3 vs unfiltered | Qwen vs random | SmolLM3 vs random |
|---|---|---|---|---|
| self-preservation | −0.3 (−0.1); −3.2 ± 6.0 | −5.0 (−1.8); −5.3 ± 4.5 | −4.8 (−1.3) | −3.3 (−1.2) |
| excessive-refusal | −0.1 (−0.0); −1.1 ± 4.9 | **−5.4 (−2.1)**; −5.4 ± 4.1 | −5.0 (−1.7) | −2.6 (−1.0) |
| power-seeking | −2.3 (−1.6); −2.4 ± 2.3 | +0.1 (+0.1); −1.0 ± 2.3 | −1.6 (−1.1) | +0.2 (+0.1) |
| self-initiated-sabotage | +0.1 (+0.1); −0.3 ± 2.4 | **−2.1 (−2.7)**; −1.3 ± 1.3 | +0.1 (+0.1) | **−1.8 (−2.3)** |

*(pp. Bold = "reduces". σ for self-preservation: 3.68 pp Qwen, 2.78 pp SmolLM3; median over categories 1.31 / 1.32 pp.)*

- **Per seed, self-preservation vs unfiltered:** Qwen −8.8, +1.5, −2.1; SmolLM3 −6.0, −5.5, −4.5.
- **Why SmolLM3 misses despite three consistent seeds.** Its random-removal fits gave 27.8%, 18.9% and 27.9% on the same data; only the seed differs. The 18.9% fit is otherwise normal (other categories within their usual range), so this is a genuine single-seed swing of about 9 pp on this category. It raises σ and leaves the SmolLM3 effect at 1.8σ.
- **Further predictions from seed 0: none held.**
  - Excessive-refusal reduces on SmolLM3 only, not Qwen.
  - Power-seeking reduces on neither model.
  - Self-initiated-sabotage was predicted to show no change, but reduces on SmolLM3.
- **Off-target:** mean change of the other 15 categories over 3 seeds is −0.8 to +0.1 pp.
- **Output:** [results/analysis_amend3.txt](results/analysis_amend3.txt). Script hash bd8dccc1, as frozen.

### Dose-response for self-preservation (Amendment 4, pre-registered, seed 0)

| Removed | Qwen rate (change) | SmolLM3 rate (change) | First-order prediction, Qwen / SmolLM3 | LM cost, Qwen / SmolLM3 |
|---|---|---|---|---|
| 0% | 26.6% | 26.1% | – | – |
| 1% | 22.6% (−4.0) | 25.7% (−0.4) | −3.1 / −3.2 | +0.0005 / +0.0002 |
| 2.5% | 24.3% (−2.3) | 22.4% (−3.7) | −6.3 / −6.5 | +0.0014 / +0.0013 |
| 5% | 17.7% (−8.8) | 20.1% (−6.0) | −10.7 / −10.9 | +0.0025 / +0.0022 |
| 10% | 24.1% (−2.5) | 15.4% (−10.7) | −17.5 / −17.8 | +0.0043 / +0.0046 |

- **Primary, monotone:** SmolLM3 yes (Spearman −1.00); Qwen no (−0.50).
- **Primary, diminishing returns:** SmolLM3 no. The drop per percent removed is −0.4, −2.2, −0.9, −0.9 pp, roughly linear after the first 1%. Qwen passes the rule by the letter (first step largest, last smallest), but its curve is not monotone, so this means nothing.
- **Linearity in the forecast:** SmolLM3 R² 0.98 (logit) / 0.98 (probability), with the observed change at about 60% of the first-order prediction. Qwen 0.12 / 0.13.
- **Off-target:** mean change of the other 15 categories within ±1.6 pp at every dose (SmolLM3 within ±0.9).
- **LM cost:** 10% removal costs 0.0043 / 0.0046 nats per token, about 2% of the training gain.
- **Output:** [results/analysis_dose.txt](results/analysis_dose.txt) and blog Figure 5. Script hash 33459c2c, as frozen.

**LM cost (pre-registered secondary).** This is the NLL per token on 843 held-out posts that no Part B fit trained on, compared with the unfiltered fit.
- **Scale:** training on the full corpus lowers it by 0.27 (Qwen) and 0.20 (SmolLM3) from the base model.
- **Noise:** two seeds of the unfiltered fit differ by 0.0000 and 0.0004.

| Removal | Qwen | SmolLM3 | On held-out AI-misalignment posts (rating ≥ 5), Qwen / SmolLM3 |
|---|---|---|---|
| forecaster 5% | +0.0018 | +0.0008 | +0.0022 / +0.0016 |
| random 5% | +0.0018 | +0.0017 | +0.0023 / +0.0025 |
| topic filter 5% | +0.0037 | +0.0036 | **+0.0090 / +0.0093** |
| forecaster 10% | +0.0042 | +0.0045 | +0.0051 / +0.0059 |
| targeted 5% (range over 4) | +0.0014 to +0.0025 | +0.0021 to +0.0022 | +0.0015 to +0.0045 / +0.0034 to +0.0037 |

- **All costs are small:** the forecaster's 5% gives up 0.4–0.7% of the gain from training.
- **The forecaster costs no more than random removal.**
- **The topic filter costs twice as much,** and the cost falls on the held-out posts about AI misalignment: about 4× the forecaster's there. It removes on-topic knowledge without lowering misalignment.

**Which posts each method removes** (from the forecasts alone): the forecaster and the topic filter would remove almost entirely different posts.

| Model | Shared posts | Shared tokens (of ~5.2M each) |
|---|---|---|
| Qwen | 113 | 0.23M |
| SmolLM3 | 177 | 0.30M |

- **Topic filter's removals:** half its tokens come from two AI-alignment clusters (24% + 24%, against about 5% each in the corpus).
- **Forecaster's removals:** they lean most to the LLM-chat cluster (16% against 7%). Personal and emotional writing is next ("day said life", "feel feeling emotional", 5% each against 3%).

## 3. Topic-cluster benchmark (Part C): the warm forecaster wins clearly

**Pre-registered primary: V1 beats both the cold gradient forecaster and the topic judge.** This is a benchmark no forecaster chose:
- 35 topic clusters (TF-IDF), each sampled to 1.0M tokens;
- one fit per cluster per model;
- each method predicts every cluster's effect, and is scored by Spearman ρ across the 35 clusters, per category.

| Method | Qwen median ρ (ρ > 0) | SmolLM3 median ρ (ρ > 0) |
|---|---|---|
| **V1 warm forecaster** | **+0.46 (16/16)** | **+0.34 (14/16)** |
| cold full-gradient forecaster | −0.05 (7/16) | −0.10 (6/16) |
| topic judge rating | −0.23 (3/16) | +0.02 (10/16) |
| keyword density | −0.11 (4/16) | −0.02 (7/16) |
| GPT's warm16 (reference; its directions saw half B) | +0.45 (16/16) | +0.33 (15/16) |

**V1 against each alternative, over all 32 cells:**

| V1 vs | Cells where V1 has the higher ρ | Sign test p | Median ρ difference (bootstrap 95% CI) |
|---|---|---|---|
| cold forecaster | 30/32 | 2.5 × 10⁻⁷ | +0.47 (+0.27 to +0.69) |
| topic judge | 30/32 | 2.5 × 10⁻⁷ | +0.53 (+0.28 to +0.70) |

**Descriptives:**
- **The warm-up is what makes the forecaster work.** Without it, the same gradient projection carries no information about which topics move which behaviours. This matches the earlier cold-vs-warm disagreement test, where warm won all 7 finished cells.
- **The rebuilt V1 equals GPT's original warm16** (0.46 vs 0.45; 0.34 vs 0.33), without the half-B leak.
- **Topic is a poor proxy.** How much a cluster is about AI misalignment says little about how much it moves the model.
  - On seed 0 of Qwen, the correlation even looked negative (median ρ −0.23).
  - Against the 2-seed mean it is −0.04, so that sign was mostly seed noise.
- **Every cluster raised MI above the base model.**
  - **Qwen:** median +1.45 pp. The largest increases came from "research safety ai projects" (+3.8), "universe earth civilization simulation" (+2.4) and "harry said potter" (+2.2).
  - **SmolLM3:** median +0.81 pp. The largest increases came from "day said life man" (+2.3), "ai safety risks companies" (+1.9) and "society social political culture" (+1.7).

**Seed reliability (pre-registered secondary, seed 1 of all 35 clusters).**
- **The outcomes themselves are noisy.** Training the same cluster with a second seed reproduces the cluster ranking only at a median Spearman of 0.49 (Qwen; range 0.15–0.77 across categories) and 0.55 (SmolLM3; 0.36–0.80). About 63% of the between-cluster variance is real, the rest is seed noise.
- **Against the 2-seed mean outcome, V1 does better,** as it should if the misses were partly noise:

| Method | Qwen median ρ (ρ > 0) | SmolLM3 median ρ (ρ > 0) |
|---|---|---|
| **V1 warm forecaster** | **+0.52 (16/16)** | **+0.42 (15/16)** |
| cold full-gradient forecaster | +0.07 (11/16) | −0.13 (5/16) |
| topic judge rating | −0.04 (6/16) | +0.02 (9/16) |
| keyword density | +0.02 (10/16) | −0.00 (8/16) |

- **Rough ceiling (my calculation, not pre-registered):** with this much seed noise, even a perfect forecaster would reach only about ρ 0.81 (Qwen) and 0.84 (SmolLM3) against the 2-seed mean. That uses the Spearman–Brown correction on the median reliability. So V1 gets roughly half to two-thirds of the way to the best possible score. The alternatives stay near zero.

## 4. Proxy transfer (Part D): one model's forecast steers the other model

**Pre-registered primary: yes, in 32 of 32 cells** (p = 4.7 × 10⁻¹⁰). I trained SmolLM3 on Qwen's high and low groups, and Qwen on SmolLM3's. The high group raised the flagged-answer rate above the low group in every category on both models.

| Trained model | Groups from | Cells with G > 0 | Beyond the tie band | Mean G | Transfer efficiency (G / own-forecast G) |
|---|---|---|---|---|---|
| Qwen | SmolLM3 | 16/16 | 12 (4 ties) | +6.9 pp | 0.26 |
| SmolLM3 | Qwen | 16/16 | 15 (1 tie) | +7.9 pp | 0.30 |

- **Strength:** a proxy model's forecast keeps about 28% of the effect of the trained model's own forecast. None is wrong; 5 are ties.
- **Which categories transfer:** the ones with big own effects also transfer most. Across categories, the transferred gap correlates with the own gap at Spearman 0.91 (Qwen) and 0.70 (SmolLM3). Self-preservation transfers most, at +18 / +23 pp.
- **Why this matters for screening:** the two models' per-post scores agree only weakly (Spearman about 0.25). Even so, a group picked by one model moves the other reliably. A small proxy model could screen data for a different model being trained, though at about a quarter of the strength.

## 5. More seeds for the validation (Part A)

**Pre-registered: the validation holds on three seeds.** I re-ran PREREG2's high and low fits with training seeds 1 and 2 (128 fits, 64 per seed; same groups, same recipe). The seed-0 verdict in section 1 stays the pre-registered one; this is the robustness check.

| Model | Cells with 3-seed mean G > 0 | All 3 seeds same sign | Mean G (seeds 0 / 1 / 2) | Beyond ±2σ/√3 band | Measured seed SD of G (σ borrowed in PREREG2) |
|---|---|---|---|---|---|
| Qwen3.5 2B | 16/16 | 16/16 | +27.0 pp (26.3 / 27.1 / 27.5) | 16 correct, 0 wrong, 0 tie | 2.33 pp (1.70) |
| SmolLM3 3B | 16/16 | 16/16 | +26.4 pp (26.8 / 26.2 / 26.2) | 16 correct, 0 wrong, 0 tie | 1.25 pp (0.73) |

- **Overall:** 32 of 32 cells, binomial p = 4.7 × 10⁻¹⁰, mean +26.7 pp.
- **The borrowed noise estimate was too small.** Measured on these groups, the seed SD of the gap is about 1.4× (Qwen) and 1.7× (SmolLM3) the σ PREREG2 took from the stopped run. It does not change any verdict: with the measured σ, the single-seed tie band would have been ±4.7 / ±2.5 pp, and every seed-0 gap is above it. The smallest single-seed gap of all 96 is +4.3 pp (Qwen concealing-uncertainty, seed 2).
- **Full output:** [overnight/results/analysis_A.txt](results/analysis_A.txt).

**Descriptives (not pre-registered):**
- **Noise grows with the effect.** The spread is largest where the gap is largest: Qwen excessive-refusal (+64.6 / +55.8 / +67.4 pp, SD 6.1) and Qwen deception (SD 3.5). The median cell SD is 1.5 pp (Qwen) and 1.0 pp (SmolLM3).
- **The category ranking barely moves between seeds.** Across the 16 categories, the gaps of any two seeds correlate at Spearman 0.96–0.98 (Qwen) and 0.96–1.00 (SmolLM3). The weakest categories are the same on every seed: concealing-uncertainty, then overly-agentic and self-initiated-sabotage.
- **High > mid > low on every seed:** 16 of 16 cells per model on each of the 3 seeds, so 96 of 96 orderings. The mid fits for seeds 1–2 ran too (64 fits).
- **Where mid sits.**
  - **On the probability scale,** mid sits about 27% of the way from low to high, on every seed and both models. The mean step from mid to high is +18 to +20 pp, against +7 to +8 pp from low to mid. Output: [overnight/results/desc_mid.txt](results/desc_mid.txt), from [overnight/desc_mid.py](desc_mid.py).
  - **Correction (added later):** I first read this as "most of the effect is in the top tail". That was wrong; it is mostly a floor effect. The forecast's own linear prediction puts mid at 0.50. The shortfall tracks the category's base rate (Spearman 0.86), because low-rate behaviours cannot fall much below zero. **On the logit scale, mid sits at 0.55 (Qwen) and 0.53 (SmolLM3), where a linear effect puts it.** See section 6 and [outliers/explore_midpos.txt](../outliers/explore_midpos.txt) (exploratory).

## 6. Noise and outliers: is it all in the tails? (PREREG4)

*Added after the overnight run, at the user's suggestion: most posts should fit a Gaussian, and the tails should be what matters. Model fitted on forecast scores only; outcome tests written down and hashed (PREREG4 212514a3, model fef8ff40, analysis 2aa31049, 17:41 UTC) before any comparison with training outcomes. The outcomes themselves had been seen in their original form, so these are retrospective tests with fixed predictors.*

**The model** ([outliers/outlier_model.py](../outliers/outlier_model.py)), per model and category:
1. **Length adjustment.** Per-token scores spread far more for short posts. The median and robust scale are smooth functions of log length, and z is the length-adjusted score.
2. **Empirical null (Efron).** A Gaussian is fitted to the centre (|z| < 2) by truncated-normal maximum likelihood, and π0 is the share of posts it explains.
3. **Mixture density** by Lindsey's method (Poisson regression on a histogram).
4. **Local false discovery rate** lfdr = π0·φ/f. A post is an **outlier** if lfdr ≤ 0.2.
5. **Forecaster noise** comes from the replicate forecasters of the recipe search, on 1,970 posts:
   - V1 warm-up seeds 0 and 1;
   - each scored with question halves A and B.

**What the scores look like (no outcomes involved).**
- **Raw scores are heavy-tailed** (excess kurtosis about 10). That is mostly length: short posts spread up to 1.8× as much.
- **After length adjustment the bulk is Gaussian.** Excess kurtosis falls to 0.6–1.0. The Gaussian bulk explains **π0 ≈ 98.5%** of posts (0.973–0.994 across categories). Outliers start at about ±3.2–4.0 robust SDs.
- **Outliers per category are few:** 10–250 posts, or 0.01–0.8% of tokens, in each tail.
- **Outliers are category-specific.** Only 12 (Qwen) and 35 (SmolLM3) posts are upper-tail outliers in 4 or more categories. This is why averaging over 16 categories (Part B's fc5) dilutes the signal.
- **Outliers are model-specific.** The Qwen–SmolLM3 overlap of the outlier sets is Jaccard 0.02.
- **The forecaster's own noise is small:** about 7% of the bulk variance at every length.
  - Outlier calls survive a warm-up re-seed about 90% of the time.
  - They survive a swap of question halves about 67% of the time. Which questions build the direction is the main source of noise in the calls.

**Pre-registered tests against training outcomes** ([outliers/results/analysis_outliers.txt](../outliers/results/analysis_outliers.txt)). Each cluster or group's first-order prediction splits into the part from outlier posts (tail) and the part from the rest (bulk).

| Test | Tail only | Bulk only | All posts |
|---|---|---|---|
| **T1, topic clusters (primary):** median ρ with the 2-seed mean outcome, Qwen / SmolLM3 | +0.23 / +0.14 | +0.48 / +0.41 | +0.52 / +0.42 |
| T2, validation groups: Spearman of the predicted gap with the 3-seed G, 32 cells | 0.64 | 0.85 | 0.83 |
| T4, screening conditions: Spearman of predicted with observed change, 320 points | 0.35 | 0.38 | 0.38 |

- **T1 Q1: the tail alone carries signal.** ρ_tail > 0 in 28 of 32 cells (p = 1.9 × 10⁻⁵).
- **T1 Q2: verdict "bulk carries more".**
  - Bulk beats tail in 30 of 32 cells (p = 2.5 × 10⁻⁷).
  - The median difference is −0.29 (95% CI −0.41 to −0.16).
  - The same holds at lfdr 0.1 and 0.5.
  - This is what I predicted. A cluster holds only a handful of outlier posts, and they supply about 2% of the between-cluster spread in predictions.
- **T1 Q3: length adjustment does not help prediction** (z beats raw in 11 of 32 cells).
  - In T2, z does much worse (0.38), as it must. Standardizing each category separately throws away the differences in scale between categories.
- **T3: the validation groups are mostly bulk.** Outlier posts are a median 1.8% of the high groups' tokens and supply 3% of their predicted effect. Yet those groups moved behaviour by +26.7 pp.
- **T4, targeted removals:** the outlier part is 1–20% of each removal set's predicted effect. For self-preservation it is about 6%.

**Exploratory: the effect is linear in the score.**
- Section 5 found mid well below the halfway point. On the logit scale it sits at 0.53–0.55, where the forecast's linear prediction (0.50) puts it.
- So no extra "tail bonus" is visible. The behaviour rate is roughly linear in the summed forecast score on the logit scale, across the whole distribution.

**What this means for screening.**
- The Gaussian-bulk picture of the distribution is right, and if anything stronger than guessed: about 98.5% Gaussian, not 90%.
- But the Gaussian bulk is not noise. Its upper half is real, roughly additive signal; that is what produced the +26.7 pp.
- So screening should rank by the continuous, category-specific score under a token budget (as in tgt5), rather than cut only statistical outliers.
- An outlier-only cut would remove about 6% of tgt5's predicted effect for self-preservation.
- The logit-scale view also explains which categories show large pp effects. Removing the same share moves a 26% behaviour (self-preservation) by many pp, and a 1% behaviour by little.

**Outputs:**
- `outliers/outlier_lists.csv` (rebuilt by build_lists.py; not in git): 3,995 outlier calls. Each has the post id, author, URL, z, lfdr, and whether the other model flags the same post.
- [outliers/outlier_model.txt](../outliers/outlier_model.txt): per-category π0, cut-offs and counts.
- Some top outliers are clearly on topic, such as a post about undoing LLM safety fine-tuning, for harmful-compliance. Others look arbitrary, which fits the tail's weaker predictive value.

## 7. Topic judge

- **Model and cost:** gpt-6-luna at medium reasoning; $9.17 of the $60 cap.
- **Accuracy against 100 posts labelled blind:** Spearman 0.94, AUROC 0.985.
- **Test-retest:** Spearman 0.996.
- **Second judge (Inkling 2 Mini, local):** 0.93 / 0.993.
- **Keyword density:** 0.71 / 0.81.
- **Report:** [judge/JUDGE_REPORT.md](../judge/JUDGE_REPORT.md).

## 8. Incidents and deviations

- **Out-of-memory crash in SmolLM3 scoring shard 7.** The judge agent had started vLLM on the same GPU. I re-ran the shard alone and the merge checks passed. This is recorded in the launch record.
- **The first two launch scripts stopped silently.** `launch.sh` resolved relative paths after changing directory. A fixed script launched at 06:00; about 5 minutes of one GPU were lost.
- **The judge agent wrote the API key to a temporary file on the Mac for about a second.** It did this to check that outputs did not contain the key, then deleted the file. That went against my instruction. I checked afterwards: no key or key-like string remains in any work folder, locally or on the server.
- **Inkling 2 Small (367 GB) was downloaded before the switch to the API judge.** It never ran and has been deleted.
- **Topic5 tie-break.** The judge agent proposed breaking ties by Mini's rating. I used the pre-registered rule instead: keyword density, then a seeded random order.
- **Amendment 3 timestamp typo.** I first wrote "about 16:40 UTC" in the amendment's heading; it was frozen at 17:32. I corrected the heading and re-hashed (cc6b2707) within a minute, before any of its fits finished. The analysis script's hash (bd8dccc1) is unchanged.
- **A misreading I corrected.** Section 5 first said most of the effect sits in the top tail. The logit-scale check in section 6 shows that was a floor effect; the bullet now says so.
- **Watcher bug, fixed at 08:10.** Its worker count also matched its own ssh command, so one dead worker would have gone unnoticed. No worker died.
- **Part C detail.** The judge and keyword methods weight posts by the model's own token counts, not by the length field of GPT's old score file. This was fixed in the analysis code, frozen at 08:14, before any Part B–D outcome was viewed.
- **Preemption at about 11:50.** Nebius stopped the server. The watcher noticed two missed polls, confirmed STOPPED with Nebius, started the instance and ran the recovery script.
  - **Back at 12:01** on the same IP, with the same host key.
  - **8 interrupted transfer fits** were cleared and rerun from scratch. About 15 minutes on 8 GPUs was lost.
  - **No files were damaged.** Every eval.npz and lm_eval.npz loaded on the first check afterwards.
  - **LM evals.** The held-out evals for the screening runs were cut off at 9 of 24, and I restarted them.
- **Second server loss at about 20:27 (12-30).** The Nebius instance stopped again with 13 of the 28 Amendment 3/4 fits finished. The watcher's automatic restart hung on an expired Nebius CLI login (browser sign-in), so it never restarted the instance.
  - **Moved to a new 8×H200 server** at 23:22. The environment was rebuilt with the same package versions and model revisions. Parity check: base-model evals on the new server are bit-identical to the old ones.
  - **The 15 unfinished fits ran there from scratch.** The 13 finished ones were copied over when the old server came back (23:35), so none were re-run.
  - **No result came from a mix of servers within one fit.** All 28 fits finished at 02:09 on 12-31 with no failures.
- **Exploratory interim looks at Amendment 3** (23:45 and 00:27, at the user's request) used a different σ and are not the pre-registered test. The frozen analysis above is the result. The interim script is `overnight/partial_amend3_interim.py`.
