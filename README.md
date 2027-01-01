# alignmentsteering

Forecasting, from gradients, which pretraining posts make a model more misaligned, and checking the forecasts with real LoRA training runs. Corpus: 43,438 cleaned LessWrong posts. Behaviors: the 16 AlignmentForecastBench (AFB) categories. Models: Qwen3.5 2B (`q35`) and SmolLM3 3B (`sm3`).

Each experiment folder has a pre-registration (`PREREG*.md`, with `.sha256`/`.time` records), the scripts it ran, and its analysis output (`analysis_*.txt/json`).

```
prepare/        fetch AFB questions (pinned commit) and tokenize the 12,800 rotated prompts -> inputs/*-full.npz
inputs/         question index, A/B question split, model pins (tokenizers.json), post metadata (posts.csv.gz, no text)
audit/          corpus cleaning: canaries, near-duplicates, benchmark overlap -> eligible_clean_ids.npy
lists/          the <50-own-words stub rule
warm/           the forecaster (V1: warm-up, Adam-preconditioned LoRA gradient projection); README = recipe + validation
  runs/         V1 forecasts: runs/{q35,sm3}/v1_A.npz, 42,158 posts x 16 behaviors
cold/           baseline: full-weight gradient at the base weights, no warm-up (runs/coldA)
fits/           train_lora.py (LoRA fit + benchmark eval), run_queue.py; PREREG1 cold vs warm (stopped at interim)
validate/       PREREG2: high / mid / low forecast groups, 3 seeds, 32 behavior-model cells
overnight/      PREREG3 + amendments 1-4: topic-cluster fits, proxy transfer, corpus filters, targeted removal, dose;
                dynq.py (GPU queue), MORNING_REPORT.md (results)
outliers/       PREREG4: Gaussian bulk vs tails of the length-adjusted forecast
judge/          topic-judge baseline (gpt-6-luna rating of how much a post is about AI misalignment) + keyword baseline
analysis/
  argue_report/ what separates aligning from misaligning posts: blind Claude readers + gpt-6-luna feature coding
    round1_consensus/   both models' tails
    round2_smollm3/     SmolLM3 only, pre-registered (PLAN.md), category-blind packets
results/        fit_evals.npz + fit_letter_mass.npz (601 fits x 12,800 prompts), lm_evals/, fits.csv, unpack_evals.py
figures/        figdata.py -> data/figdata.json -> make_figures.py, make_fig5_argue.py -> png/
docs/           DECISIONS.md (run log), path_changes.patch (every change from the scripts as run)
```

## Quick start

```bash
python results/unpack_evals.py            # fits/out/<fit>/eval.npz from the bundle
python validate/analyze_v2.py validate/groups
python overnight/analyze_overnight.py      # also analyze_amend3.py, analyze_dose.py
python outliers/outlier_model.py          # outliers/{q35,sm3}.npz, needed by figures/ and analysis/
```

GPU side: put the pinned models (`inputs/tokenizers.json`) in `~/models/{q35,sm3}` or set `AS_MODELS`. Post texts go in `inputs/all.json`, a JSON list indexed like `posts.csv.gz`. Then run `warm/warmup.py` and `warm/run_scoring.sh` (see `warm/README.md`), followed by `fits/run_queue.py` or `overnight/dynq.py`. Scripts find the repo root by themselves; override it with `AS_ROOT`. Older docs write paths as `~/clean/...`, which means the repo root.

## Not included

- **Post texts.** They are the authors' writing. Each post's `post_id`, URL and text hash are in `inputs/posts.csv.gz`. The corpus came from the Hugging Face dataset `x65617379/lesswrong_260509` (revision `7cf47bb`), with missing posts filled in from the LessWrong API.
- **AFB questions.** They carry a canary, so `prepare/fetch_benchmark.py` downloads them at the pinned commit instead.
- **LoRA weights, the warm-up state, the 28 GB of raw fit outputs, reader notes and judge reasons.**

MIT license.
