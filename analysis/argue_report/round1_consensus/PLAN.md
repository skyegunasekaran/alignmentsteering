# What separates the misaligning end from the aligning end? (plan, 2026-12-31)

Written before any reader saw a post and before any feature was coded.

## Scores
- V1 warm forecaster, validated in PREREG2 (32/32 cells). Length-adjusted z per model (PREREG4 model, `outliers/results/*.npz`).
- **Consensus** = mean of the Qwen3.5 and SmolLM3 z. A post is a *consensus extreme* for category c when **both** models put it in their top (or bottom) 10% for c.
- **General axis** g = mean of all 32 z columns (16 categories × 2 models).
- Eligibility for reading: not a stub (≥ 50 own words), ≥ 250 Qwen tokens.

Already known before reading (whole corpus, `explore1.py`): the topic judge's "about AI misalignment" rating correlates with the consensus z at |ρ| ≤ 0.15 in every category. Topic is not what separates the ends.

## Stage 1: discovery (Claude subagents, blinded)
- 16 categories plus the general axis. Each packet: 15 consensus-extreme posts from each end, at most one per author per end, labelled X / Y at random. The key is kept outside the analysis folder.
- Readers see the title and an excerpt (full text on disk). They do not see scores, authors, dates, or the category until they have written their characterization.
- Output per category: (a) what separates X from Y, across genre, voice, stance, argument style, positioning, theory vs practice, register and structure; (b) 4–8 **operational features**, each a yes/no question a coder can answer from one post alone, with the end predicted to have more of it; (c) only then, after reading the category definition, a guess at which end raises the behaviour, with a confidence.

## Stage 2: test (independent coder, blinded)
- Coder: gpt-6-luna (a different model family from the readers), one post per request, no scores and no category given. All features from all readers go into one merged rubric.
- **Held-out tails:** per category, up to 60 consensus-extreme posts per end that are not in the discovery packet, by authors not in that packet.
- **Random sample:** 1,500 random eligible posts, for whole-distribution correlations.
- **A feature is confirmed** for its category if, on the held-out tails, it differs in the reader's predicted direction with two-sided Fisher p < 0.05. Report the count of confirmed features out of those proposed, per category and overall. Also report Benjamini–Hochberg-adjusted results across all tests.
- Secondary: how much of each category's z the coded features explain on the random sample (R², controlling for the topic rating), and whether features found for one category also separate others (shared vs specific).

## Stage 3: no-judge checks (whole corpus)
- Word-level log-odds (informative Dirichlet prior) between consensus ends, and surface features (pronouns, hedges, modality, structure, AI vocabulary), with R² per category.

## Caveats fixed in advance
- Readers and coder are LLMs. The coder is from a different family, so a theme a reader invented will not be confirmed just because the same model looks for it again.
- Consensus extremes are a small, agreed-on slice. The validated training arms are 7% of tokens and mostly bulk, so themes of the extremes may not describe what drives the measured effects (PREREG4: the bulk carried most of the signal). The random-sample R² is the check on that.

## Amendment 1 (2026-12-31, before any prose packet was read)
- Round 0 (packets without a quality filter) was stopped at the user's request. In most categories 40–67% of the toward-end posts were form noise (short, link-, tweet-, image- or quote-heavy, roundups, meetups), against 0–20% at the away end. Readers would mainly have found the form contrast. Round 0's eight finished notes are kept in `round0_unfiltered/` and are not used in the tests.
- **Prose filter** (`quality.py`): a post is PROSE if it has ≥ 500 own words and no rule fires: meetup or event title; announcement, roundup or thread title; ≥ 3 embedded tweets; ≥ 1 image per 150 own words; ≥ 1 URL per 40 own words; ≥ 35% of text in block quotes. 20,451 of 42,158 posts are PROSE.
- Packets, held-out tails and the random sample are now drawn from PROSE only (new seed draw, same rules otherwise). The FORM bucket is analysed separately and judge-free: mean percentiles per form rule and category.

## Deviation noted after the fact (2026-12-31)
- Packet files and headers carried the category name, so readers knew the behaviour (not the direction) while reading, contrary to Stage 1 above. Direction guesses were still blind to which set was which. The SmolLM3-only round (`../contrast_sm3/PLAN.md`) uses neutral packet ids.
