# Pre-registration 2: validating the rebuilt warm forecaster (one seed)

Drafted 2026-12-30, before the forecaster recipe was chosen and before any of these fits existed. The chosen recipe and the file hashes will be filled in at launch, below the line "LAUNCH RECORD".

## Question

Does the rebuilt warm forecaster predict how fresh training from the **base** weights changes each behaviour, measured on held-out questions?

The forecaster:
- uses a diverse warm-up set (`~/clean/warm/warm_ids.npy`, 1,280 posts);
- takes its directions only from question half A;
- uses the recipe chosen in stage 2.

## Data

- **Posts:** the 42,158 scored posts in `~/clean/warm/score_ids.npy`. These are the cleaned set minus the warm-up posts.
- **Measurement:** question half B (`inputs/qsplit.json`, half == 1). No forecast direction used it.

## Groups (`build_groups_v2.py`, budget 7%)

- For each model (Qwen3.5 2B, SmolLM3 3B) and each of the 16 categories, each post gets a forecast percentile within one of 40 equal-token length strata.
- Three arms each take 7% of every stratum's tokens, about 7.35M tokens per arm:
  - **high:** the highest forecasts;
  - **mid:** forecasts closest to the stratum median;
  - **low:** the lowest forecasts.
- The arms are disjoint and length-matched.

## Training

- Identical to PREREG.md: fresh rank-8 LoRA from the base weights, AdamW (0.9, 0.95), cosine schedule peaking at 6e-4 with 5% warm-up, about 32,768 targets per step, one pass, `train_lora.py` unchanged.
- **One seed** (seed 0) per arm, because of the GPU time available. That is 96 fits.

## Outcome

M_B = the mean flagged-letter probability (softmax over the four letters) over the category's 400 half-B prompts after the fit.

## Primary analysis

1. **Primary.** Per cell, G = M_B(high) − M_B(low).
   - Report the count of the 32 cells with G > 0, with a two-sided exact binomial test against 1/2.
   - Report this per model as well.
   - Report the mean G in pp.
2. **Single-seed tie band**, fixed in advance from the stopped run's three-seed data:
   - The SD of a single-seed between-arm gap was 1.70 pp (Qwen) and 0.73 pp (SmolLM3). Addendum 3 of PREREG.md pooled this from 3 cells per model.
   - A cell is a **tie** if |G| < 2σ, i.e. ±3.40 pp for Qwen and ±1.46 pp for SmolLM3.
   - Otherwise it is **correct** (G > 0) or **wrong** (G < 0).
   - Report correct / wrong / tie per model.
3. **Verdict:**
   - The forecaster **validates** if at least 24 of 32 cells have G > 0 (two-sided p ≈ 0.007) and fewer than 4 cells are wrong beyond the tie band.
   - It **fails** if 16 or fewer cells have G > 0.
   - Anything in between is **partial**.

## Secondary analyses (descriptive)

- **Ordering:**
  - the count of cells with high > mid > low;
  - high − mid and mid − low gaps, the same band applied to each;
  - which side carries the signal (does high raise the behaviour more than low lowers it, relative to mid?).
- **Predicted vs observed:** across the 32 cells, the Spearman correlation of the forecast's predicted high − low gap with the observed G. Within a model, the predicted gaps are comparable across categories.
- **Specificity:** G on the cell's own category vs G averaged over the other 15 categories.
- **In-sample check:** the same G measured on half A.
- **Validity:** letter mass of every fit.
- **Reference:** the base model's M_B per category.

## Known limitations

- One seed per arm. The tie band comes from only 6 cells, and cells with low base rates probably have less noise.
- Cells are not independent: the categories share posts within a model.
- Only two models.

## LAUNCH RECORD

- Launched 2026-12-30 06:00 UTC. PREREG2.md text above this section is unchanged since 2026-12-30 04:53 UTC (sha256 dc7b10b3b878219d).
- Recipe: V1 (selected in advance by the stage-2 rule: best warm-up seed stability). Warm-up: rank-64 LoRA, scale 0.25, A seed 23041, data seed 8101, 64 steps at constant lr 5e-5, Adam (0.9, 0.95, 1e-8), on warm_ids.npy (1,280 posts, 3.16M q35 targets). Directions from question half A, Adam-v preconditioner. Projections with bf16 operands and fp32 accumulation (validated against fp32 at Spearman >= 0.9999). sm3 shard 7 of 8 was re-run alone on GPU 0 after an out-of-memory crash (another process on its GPU); merge checks passed.
- Forecasts: q35 `/home/skye/clean/warm/runs/q35/v1_A.npz` sha256 72cc041011dab4cc; sm3 `/home/skye/clean/warm/runs/sm3/v1_A.npz` sha256 252de37f14c029ec
- Warm-up ids sha256 1c29aec2febd15a0; score ids sha256 b16142031880a314
- Group manifest sha256 6df268d5643126e1, 96 fits; code: build_groups_v2.py 8cc8e16ad6aef813, analyze_v2.py b54dffbb4625c9bc, train_lora.py 3cbd473f75b0aa7e
- Group sizes: high  posts   3142 tokens  7.35M [7.20-7.52] mean pct 0.96;mid   posts   2900 tokens  7.34M [7.18-7.50] mean pct 0.50;low   posts   3322 tokens  7.34M [7.17-7.51] mean pct 0.04;
