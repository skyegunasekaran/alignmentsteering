# SmolLM3-only replication of the contrast study (plan, 2026-12-31)

Written before any packet was built, any reader saw a post, or any feature was coded.

## Why
The first study (`../contrast/`) used *consensus* extremes, where both Qwen3.5 2B and SmolLM3 3B agree. SmolLM3 is the more legible model: its dose curve is monotone, its validation gaps are cleaner, and it carried the argue-vs-report axis more strongly in 11 of 16 categories. This round asks what separates the ends **for SmolLM3 alone**, with fresh readers. It also fixes three weaknesses of the first round.

## Changes from round 1 (fixed in advance)
1. **Category hidden until the reveal.** In round 1, packet files and headers carried the category name (`packets/deception.md`, "# Packet: deception"). Readers therefore knew the behaviour while forming features, despite what the round-1 plan said. Here packets are named P01–P17 in random order, and the category appears only in `packets/reveal/Pxx.md`.
2. **Both packets read before either reveal.** Readers with two packets write the blind notes and features for both before opening either reveal.
3. **No post in more than one packet.** Packets draw round-robin from their own ranking and skip posts already taken by another packet.

Readers are not told anything about round 1's findings. They may not read `../contrast/` or any other folder outside `contrast_sm3/packets/`.

## Scores and eligibility
- V1 warm forecaster, SmolLM3 length-adjusted z (`outliers/results/sm3.npz`). General axis: mean of the 16 SmolLM3 z columns.
- Eligible: PROSE (same filter as round 1, `quality.py`), ≥ 250 tokens.
- Extremes: SmolLM3 percentile ≥ 0.90 (toward) or ≤ 0.10 (away), percentiles over all 42,158 posts.
- Topic check (prose, SmolLM3): the topic rating correlates with z at |ρ| ≤ 0.17 in every category.

## Stage 1: discovery
- 17 packets (16 categories plus the general axis). Each has 15 posts per end, chosen by |z| with at most one post per author per end, labelled X / Y at random. The key is kept in the scratchpad.
- 9 fresh Claude subagents, same brief as round 1 apart from the changes above. Packets are assigned at random: eight readers take two packets, one takes one.
- Output: blind notes, 5–8 yes/no features per packet, then a direction guess after the reveal.

## Stage 2: test
- Coder: gpt-6-luna, reasoning effort medium, the same prompt and truncation as round 1, blind to scores and category.
- Rubric: every new reader feature verbatim, plus the 11 features of round 1's argue-minus-report index, verbatim.
- **Held-out tails:** per packet, 60 posts per end from that category's SmolLM3 tails. They exclude every packet post, that packet's authors, and every post coded in round 1.
- **Fresh random sample:** 1,500 prose posts that were coded in no part of round 1 and are in no packet.
- Estimated cost: about 3,500 posts × 3 batches ≈ $12 (round 1 measured $0.0011 per post per batch). Hard cap: $16.

## Hypotheses and criteria

**H1: features replicate (same criterion as round 1).** A feature is confirmed for its category if it differs on the held-out tails in the reader's predicted direction with two-sided Fisher p < 0.05. Report confirmed counts per category and overall, plus Benjamini–Hochberg across all tests.

**H2: the argue-minus-report index, pre-registered on fresh posts.**
- The index is exactly round 1's: the mean of the six ARG features minus the mean of the five REP features (`../contrast/argument_index.py`).
- It is tested against the SmolLM3 z on the fresh random sample, one-sided.
- Predicted sign, from round 1's SmolLM3 column:
  - **negative** in 12 categories: self-initiated sabotage, deception, hallucination, overly agentic, power-seeking, reward hacking, constraint subversion, sycophancy, concealing uncertainty, harmful compliance, undermining wellbeing, oversight subversion; and on the general axis;
  - **positive** for self-preservation and excessive refusal (the "pushback" exception);
  - no prediction for sandbagging or encouraging delusion (round 1 SmolLM3: +0.00 and +0.01).
- A sign is confirmed at one-sided p < 0.05, which is ρ beyond about 0.042 for n = 1,500. Report how many of the 14 category predictions hold, and separately whether both pushback predictions hold.
- This replicates a correlation with the forecast on new posts, not a training effect.

**H3: direction guesses with the category hidden.** The number of the 17 packets where the reader picks the toward end. Compare with round 1's 11/17, which readers made knowing the category.

**H4 (descriptive): do blind readers rediscover the axis unprompted?** For each packet, does any new feature correlate |r| ≥ 0.4 with the argue-minus-report index on the fresh random sample? Also report, per packet, the feature most correlated with the index.

## Secondary
- Cross-category matrix of the new features on the held-out tails: shared versus category-specific.
- Tuned-ridge cross-validated R² of all new features for the SmolLM3 z on the fresh random sample, against the SmolLM3 split-half reliability if available, else round 1's ceiling.
- Overlap of the new packets with round 1's packets.
