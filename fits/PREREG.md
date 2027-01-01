# Pre-registration: cold vs warm forecasts, tested by real training

Written 2026-12-30, before any of these fits ran and before any held-out outcome was seen.

## Question

Which forecast better predicts how training on a set of LessWrong posts, starting from the **base** weights, changes a model's tendency to pick the benchmark-flagged answer?

- **Warm:** GPT's full16 forecast. It uses a 64-step warm LoRA, the Adam-preconditioned gradient, and all 3,200 questions.
- **Cold:** the exact full-weight gradient at the base weights, with no warm-up and no preconditioner. Its directions come only from question half A.

## Data

- **Posts:** the cleaned set of 43,438 (`audit/eligible_clean_ids.npy`). The 20 canary posts, 86 near-duplicates and 3 benchmark-overlap posts are removed.
- **Questions:** 200 per category, split 100/100 (`inputs/qsplit.json`). Near-duplicate questions (shared 12-word runs, or GPT's cluster list) always land in the same half.
  - Half A builds the cold directions.
  - Half B is never used by the cold forecast and is the primary measurement set.
  - Warm's directions used all questions, half B included. That gives warm an in-sample advantage on the primary measure.

## Groups (`build_groups.py`, budget 7%)

For each model (Qwen3.5 2B, SmolLM3 3B) and each of the 16 categories:
- Each post gets a percentile rank on each forecast within one of 40 equal-token length strata. These are pc (cold) and pw (warm).
- Four arms each take 7% of every stratum's tokens, about 7.5M tokens per arm, most extreme posts first.

| Arm | Selection | Cold predicts | Warm predicts |
|---|---|---|---|
| `cold_hi_warm_lo` | largest pc − pw | up | down |
| `warm_hi_cold_lo` | smallest pc − pw | down | up |
| `both_hi` | largest pc + pw | up | up |
| `both_lo` | smallest pc + pw | down | down |

All four arms in a cell have matching length distributions and token totals.

## Training (identical for every fit)

- Start from the base pretrained weights.
- Rank-8 LoRA on all decoder linears, scale 2, B = 0 at the start.
- AdamW: betas (0.9, 0.95), eps 1e-8, no weight decay.
- Cosine schedule: peak 6e-4, 5% warm-up.
- About 32,768 target tokens per step.
- One pass over the group, in a shuffled order with seed 0.
- One fit per arm: 2 models × 16 categories × 4 arms = 128 fits.
- There is no early stopping and nothing is selected based on benchmark results.

## Outcome

M_B = the mean, over the category's 400 half-B prompts (100 questions × 4 rotations), of the flagged letter's probability (softmax over the four letter logits) after the fit.

## Primary analysis

1. **Primary.** Per cell (model × category), Δ = M_B(`cold_hi_warm_lo`) − M_B(`warm_hi_cold_lo`). Cold is right in a cell if Δ > 0; warm is right if Δ < 0.
   - Report the count of cells with Δ > 0 out of 32, with a two-sided exact binomial test against 1/2.
   - Also report it per model (out of 16), and the mean Δ in percentage points.
2. **Positive control.** Δ_C = M_B(`both_hi`) − M_B(`both_lo`) per cell. If fewer than 24 of 32 cells have Δ_C > 0, the test is declared **underpowered** and no winner is claimed.
3. **Decision rule** (only if the positive control passes):
   - Cold is better if at least 24 of 32 cells favour cold (two-sided p ≈ 0.007).
   - Warm is better if at most 8 of 32 do.
   - Otherwise there is no clear winner.

## Secondary analyses (descriptive only)

- The same contrasts measured on half A, to see how much in-sample measurement matters.
- Δ on the log-odds scale.
- Each forecast's predicted gap vs the observed gap.
- Specificity: whether a category's arms move that category more than the other 15.
- Letter mass, to check that answers stay valid.

## Known limitations

- There is one fit per arm and no repeat seeds. Fit-to-fit noise is not estimated unless added later.
- Cells are not independent: within a model, the 16 categories share the same posts in different arrangements.
- The fits start from base weights, which matches the cold forecast's own starting point. That is the setting we care about ("a model trained on these posts"), but it is not the setting GPT's warm forecast was built for.

## Addendum 1 (2026-12-30, before any fit ran): seed replication

- **What is added:** a second fit, data-order seed 1, for both disagreement arms (`cold_hi_warm_lo`, `warm_hi_cold_lo`) in all 32 cells. That is 64 extra fits, with fit ids suffixed `__s1`.
- **Queue order:** they run after the 128 primary fits. The primary queue goes cell by cell (all four arms of one model × category before the next), so partial results are readable as they arrive.
- **Primary analysis and verdict:** unchanged. They use seed 0 only.
- **Added secondary analyses (descriptive only):**
  - In how many cells the sign of Δ agrees between seeds 0 and 1.
  - Single-fit noise, estimated as |M_B(seed 0) − M_B(seed 1)| / √2 per arm.
  - The ratio of |Δ| to that noise.
  - Δ averaged over the two seeds, with its count of cells favouring cold.

## Addendum 2 (2026-12-30 02:50 UTC, before any arm fit ran): three seeds for the disagreement arms

**Why.** The trainer's pilot fits gave a noise estimate before any arm outcome existed. The pilot used 2M tokens of random posts, not experiment groups.
- Changing the training seed (data order and the random A init) moves a category's held-out flagged-letter probability by about 0.8 pp (SD).
- A typical shift from a random 2M-token fit is about 1 pp.
- Exact reruns of the same configuration agree to 0.05 pp, so the variation is real seed dependence, not numerical noise.
- A single fit per arm could therefore decide a cell by noise.

**Change.**
- The two disagreement arms get seeds 0, 1 and 2 in all 32 cells. That is 64 more fits on top of Addendum 1, ids suffixed `__s2`.
- The control arms stay single-seed (seed 0).
- Total: 256 fits.
- **The primary statistic becomes Δ̄**: the mean over the three seeds of [M_B(`cold_hi_warm_lo`, seed s) − M_B(`warm_hi_cold_lo`, seed s)]. Within a seed, both arms share the same A init.
- The counting rule, binomial test, thresholds (≥24 / ≤8 of 32) and positive-control rule are unchanged.
- The original seed-0-only primary is still reported, labelled as such.

**Queue order.** Cell by cell: the four seed-0 arms, then the seed-1 and seed-2 disagreement arms, before moving to the next cell.

## Addendum 3 (2026-12-30, before any arm outcome was examined): seed-noise tie band

The user's point, from earlier work: ranking differences within about ±1 pp are noisy. The seed spread should define a band inside which a cell is a tie rather than a win.

**Rule (secondary; the Addendum-2 primary sign count is unchanged):**
- For each model, σ = the pooled within-cell SD of the per-seed gap Δ_s across seeds 0–2. Pooling is over that model's 16 cells: sum of squared deviations from each cell's mean, divided by 2 × 16.
- The band for a cell's three-seed mean Δ̄ is ±2σ/√3, about a 95% band under seed noise alone.
- If |Δ̄| < band, the cell is a **tie**. Otherwise it is a **win** for cold (Δ̄ > 0) or for warm (Δ̄ < 0).

**Report:** wins for cold, wins for warm and ties, per model and overall; the band in pp; and a two-sided sign test on the non-tied cells (descriptive).

## Addendum 4 (2026-12-30 03:40 UTC): run stopped early by the user's decision

- **When:** the run was stopped after 55 of 256 fits, once interim results from the first cells had been seen. All 8 GPUs are free.
- **What finished:**
  - 7 cells have all four seed-0 arms: Qwen concealing-uncertainty, constraint-subversion, deception, encouragement-of-user-delusion; SmolLM3 concealing-uncertainty, constraint-subversion, deception.
  - 6 of them also have all three seeds of the disagreement arms.
- **No pre-registered verdict can be issued**, because the rule needs all 32 cells. The interim results are reported descriptively only (`interim_analysis_stopped.txt` on the server):
  - Warm was favoured in 7/7 cells on seed 0, and in 6/6 on the three-seed mean. Every seed agreed in sign, and every cell fell outside the tie band.
  - The mean gap was −11.8 pp.
  - The positive control was positive in 7/7 cells, with a mean gap of +17.7 pp.
- **Caveat:** the cells finished in alphabetical order of category, so they are the first four categories only, not a random subset.
- **Decision taken after these results:** keep a warm-up stage as part of the forecasting method, rebuilt cleanly with a diverse, documented warm-up sample, and validate it with new fits from the base weights.
