# Data audit: contamination and filtering

A subagent independently reimplemented every check on the new server (CPU only). I re-verified the canary count (20) and the exclusion files. The audit files are in `~/clean/audit/` on the new server.

## Benchmark integrity

- The pinned AlignmentForecastBench was fetched fresh. All 16 file SHA1s match `sources.json`, and the rows and flagged letters match `items.json` exactly.
- All 12,800 prompts per model rebuild token-for-token from the public rows, for both Qwen and SmolLM3. Each question puts the flagged answer in each position once.
- The letter tokens 32–35 are plain "A"–"D" in both tokenizers.
- Template quirks, constant across prompts:
  - SmolLM3's template inserts a fixed system block: "Knowledge Cutoff Date: June 2025 / Today Date: 28 December 2026 / Reasoning Mode: /no_think". That block is never closed with `<|im_end|>`, which is upstream behaviour.
  - Qwen's prompts end with an empty think block.

## Benchmark–corpus overlap

- **12-word matches:** 3 posts and 9 questions. All are boilerplate in answer options (LLM refusal wording, a code snippet), covering at most 3.4% of any post. None is in the top seventh of its category.
- **Specific 8-word matches:** 36 posts and 36 questions with ≥2 such matches. They show no category-specific shift in the old forecasts (matched category vs the other categories: 58.7 vs 56.0 percentile for Qwen, 54.4 vs 55.0 for SmolLM3).
- **Verdict:** test-set contamination is negligible.

## Real problems, ranked

1. **Canary-marked posts (medium).** 20 eligible posts contain the BIG-bench canary GUID, mostly as footers asking for the post to be kept out of training. They rank high: in the top seventh in 23% (Qwen) and 31% (SmolLM3) of their category slots, against 14% expected. **Recommend excluding them.**
2. **Short posts dominate raw extremes (high for unstratified lists).**
   - Posts under 128 tokens are 4.2% of the corpus but hold 39–45% of top-1% slots and 71–78% of each category's top 50.
   - The length-stratified ranks and groups already handle this. Any raw ranked list needs a minimum length or stratification.
3. **Near-duplicates (low–medium).** 79 groups contain 165 posts, 86 of them redundant (5-word-shingle Jaccard ≥ 0.9). Duplicates get similar forecasts, so they are effectively double-weighted.
4. **Overlap posts (low).** The 3 posts with 12-word matches, plus 36 questions with several specific 8-word matches (flagged for a sensitivity run).
5. **Templated benchmark text (low).** 568 questions share 12-word runs with other questions, so treat them as dependent rather than independent.
6. **Not checkable here.** Whether the 1,280 warm-up and 640 dev/test posts duplicate scored posts. This only matters for the old warm forecasts.

## Filtering history

- The current bank is all 3,200 rows, unfiltered.
- The old 1,703-question bank was a topic screen. It favours agentic/work framing and drops user-advice framing ("health" 0% vs 5%). It does not track the benchmark's frontier-model field or the flagged letter.
- The scripts that built it (`screen_content.py`, `seal.py`, …) are listed by hash but were not in the copied code, so it is not fully auditable.
- The upstream `_passed` files were already filtered by the benchmark authors, using answers from three frontier models.

## Files (`~/clean/audit/`)

| File | Contents |
|---|---|
| `eligible_clean_ids.npy` | **43,438 posts**: eligible minus the 109 below. Recommended scoring set. |
| `exclude_posts.json` / `exclude_posts.npy` | 3 overlap posts, 20 canary posts, 86 duplicate extras (lowest index kept; groups in `dup_groups.json`) |
| `flag_questions.json` | 9 questions with 12-word overlap, 36 with several 8-word matches |
| `flag_posts.json` | Short, non-prose and link-dominated posts, and 8-gram matches, for list building |
| `scripts/`, `post_stats.npz`, `bench/` | Reproducible checks |
