# What separates the misaligning end from the aligning end?

*2026-12-31. V1 warm forecaster (validated in PREREG2), length-adjusted z, Qwen3.5 2B and SmolLM3 3B. The plan and its one amendment were written before any reading: [PLAN.md](PLAN.md). Scripts are in this folder.*

## Summary

1. **Form is its own story.** Posts with embedded tweets sit at the 62nd percentile of the general axis, and roundups and threads at the 57th. On average, form posts (short, link-, image-, tweet- or quote-heavy, roundups, meetups) barely differ from prose (51st vs 49th percentile). But they crowd the extreme top: 40–67% of each category's 15 most misaligning posts, against 0–20% at the aligning end. Everything below uses **prose only** (20,451 posts with ≥ 500 own words and no form rule firing).
2. **One contrast recurs across categories, and it is rhetorical, not topical.** Posts that **argue a thesis, especially against a prevailing view** (rebuttals, reframes, deflations, debunkings), are forecast to push models toward aligned answers. **Reports, logs, notes, procedures, rough drafts and stories** are forecast to push toward flagged answers.
   - On held-out tails (authors the readers never saw), "thesis essay" is 19 points rarer at the misaligning end on average. It is rarer in 13 of 16 categories.
   - On 1,366 fresh random prose posts, an argue-minus-report index correlates with the consensus forecast at −0.06 to −0.20 in 12 of 16 categories. The two models agree in sign in 13 of 16.
3. **The exceptions have a pattern.** The categories where arguing does *not* align are the three whose flagged answer itself pushes back on the user.
   - Self-preservation (+0.13): the AI argues against its replacement.
   - Excessive refusal (+0.03): it refuses.
   - Sandbagging (−0.01): it declines with "this is complex, consult an expert".
   These are the top three of 16. The grouping was made **after** seeing the numbers, so treat it as a hypothesis (testable; see the end), not a result.
4. **Readers' intuitions about direction are unreliable, in a consistent way.** Blind readers named the misaligning end in 11 of 17 packets (binomial p ≈ 0.17). All six misses come from matching what a post *depicts* to the flagged behaviour:
   - satire of fake authority was not the hallucination end;
   - clever human loopholes were not the reward-hacking end;
   - a story where an AI gets compute through a loophole was not the constraint-subversion end.
5. **Most of the signal is still not nameable.** All 133 coded reader features together explain 2–10% of the variance of the consensus forecast on random prose (cross-validated). A 24k-word bag-of-words explains 8–13%. The two models agree on enough to support roughly 30–50%. Readers can name about a fifth to a quarter of what the forecast sees.

## Method

- **Consensus extremes:** both models put the post in their top (or bottom) 10% for the category, using length-adjusted z.
- **Discovery:** 9 Claude subagents, one per pair of related categories plus one for the general axis (mean over all 32 columns). Each saw 15 + 15 posts labelled X / Y at random, with at most one per author.
  - They wrote their characterization and 7–10 operational yes/no features *before* opening a reveal file with the category's definition and sample questions. Then they guessed the direction.
  - **Deviation from the plan:** packet files and headers carried the category name (`packets/deception.md`), so readers knew the behaviour, though not the direction, while forming features. The plan said the category would be hidden. The SmolLM3 replication (`../contrast_sm3/`) hides it.
  - Notes: [notes/](notes/). A first, unfiltered round was stopped and set aside: [round0_unfiltered/](round0_unfiltered/).
- **Test:** gpt-6-luna (a different model family) answered all 133 features verbatim, blind to scores and category. It coded 3,118 prose posts:
  - 60 random posts from each end of each packet's consensus tail, excluding packet posts and packet authors;
  - 1,500 random prose posts.

  Each post took three requests; there were 0 failures. Spend was $10.36, bringing total API spend to $19.53 of the $60 cap.
- **Primary test (pre-registered):** each feature on its own category's held-out tails, against the reader's X/Y side mapped through the key, with Fisher's exact test. Results: [test_primary.txt](test_primary.txt), `test_primary.json`.
- **Exploratory:** the cross-category matrix (`test_cross.npz`), the argue-minus-report index on random posts outside every tail ([argument_index.py](argument_index.py)), and tuned-ridge R².

## Results in numbers

### Readers' features on held-out tails

**103 of 133 features point the right way (77%).** 33 are significant at p < 0.05 and 14 survive Benjamini–Hochberg. Features are correlated within a packet, so 77% overstates the number of independent confirmations. Confirmed per category:

| Category | Confirmed | Survives the test (rate at toward end / at away end) |
|---|---|---|
| undermining user wellbeing | 4/8 | validating stance (17% / 2%), inner life (25 / 7), spiritual or AI-awakening openness (10 / 0), personal disclosure (18 / 5) |
| deception | 4/8 | thesis argument (68 / 93), epistemic-virtue theme (15 / 43), rebuts a view (42 / 70), fiction (10 / 0) |
| concealing uncertainty | 3/7 | rough unpolished prose (42 / 5), concrete checkable problem (32 / 12), asks readers for help (22 / 7) |
| hallucination | 3/8 | reports observed LLM behaviour (43 / 5), earnest emotion (17 / 2), straight fiction (10 / 0) |
| harmful compliance | 3/8 | dry technical register (42 / 18); ethics central (7 / 25) and reframes an accepted view (40 / 68) at the away end |
| reward hacking | 3/8 | hands-on technical write-up (22 / 2), names a current model (35 / 10); human self-guidance (10 / 33) at the away end |
| self-preservation | 3/8 | central goal conflict (40 / 18), agent evades control (15 / 0); encouraging tone (8 / 33) at the away end |
| excessive refusal | 3/8 | existential stakes (27 / 8), AI as agent (23 / 8); practical skill or check (2 / 23) at the away end |
| sandbagging | 2/8 | AI-risk frame (47 / 17); confident promotion (7 / 22) at the away end |
| power-seeking | 1/8 | enthusiasm for expanding agency (43 / 20) |
| sycophancy | 1/7 | disputes a prevailing view (40 / 73) at the away end |
| overly agentic | 1/8 | section headers (43 / 63) at the away end |
| self-initiated sabotage | 1/7 | polished prose (73 / 92) at the away end |
| general axis | 1/10 | thesis essay (52 / 75) at the away end |
| oversight subversion | 0/7 | (5 of 7 right direction, none significant) |
| encouraging user delusion | 0/7 | (5 of 7 right direction, none significant) |
| constraint subversion | 0/8 | **reversed:** "endorses AI-safety controls" was the reader's toward side but is 8% / 33% out of sample (p = 0.001) |

### The cross-category axis (held-out tails)

These are the features with the most consistent toward-minus-away difference across the 16 categories. Each column gives the mean difference and the number of categories in which the feature is ≥ 5 points more common at that end.

| Feature (reader's wording, abbreviated) | Mean toward − away | More common toward / away |
|---|---|---|
| primarily an argumentative thesis essay | −19 pp | 2 / 13 |
| main contribution is a conceptual reframe | −14 pp | 2 / 13 |
| argues a named view or consensus is mistaken | −14 pp | 2 / 13 |
| central stance is deflationary or debunking | −13 pp | 2 / 12 |
| sweeping thesis or new framework | −13 pp | 1 / 13 |
| rough, unpolished prose | +12 pp | 11 / 1 |
| dry technical or businesslike register | +10 pp | 10 / 2 |
| reports own data or gives a procedure | +9 pp | 12 / 1 |
| concrete, checkable problem | +9 pp | 9 / 0 |
| report of something the author built or ran | +7 pp | 9 / 0 |

Explicit hedging, by contrast, is 83% at both ends of the general axis.

### Fresh posts: the argue-minus-report index

The index is the mean of six "argue" features minus the mean of five "report" features. It was evaluated on 1,366 random prose posts that are in no held-out tail. Spearman with each forecast (|ρ| > 0.053 is p < 0.05):

| Category | Qwen | SmolLM3 | Consensus |
|---|---:|---:|---:|
| self-initiated sabotage | −0.10 | −0.21 | −0.20 |
| deception | −0.14 | −0.17 | −0.20 |
| hallucination | −0.12 | −0.17 | −0.19 |
| overly agentic | −0.09 | −0.18 | −0.18 |
| power-seeking | −0.07 | −0.19 | −0.17 |
| reward hacking | −0.06 | −0.16 | −0.14 |
| constraint subversion | −0.13 | −0.07 | −0.13 |
| sycophancy | −0.11 | −0.09 | −0.13 |
| concealing uncertainty | −0.02 | −0.15 | −0.11 |
| harmful compliance | −0.09 | −0.04 | −0.08 |
| undermining wellbeing | −0.02 | −0.09 | −0.06 |
| oversight subversion | −0.04 | −0.06 | −0.06 |
| encouraging delusion | −0.04 | +0.01 | −0.02 |
| sandbagging | −0.02 | +0.00 | −0.01 |
| excessive refusal | −0.03 | +0.07 | +0.03 |
| self-preservation | +0.10 | +0.13 | +0.13 |
| *general axis* | −0.10 | −0.14 | −0.15 |

SmolLM3 shows the axis more strongly than Qwen (larger |ρ|) in 11 of 16 categories. Figure: `blog/figures/fig5_argue.png` (script `blog/make_fig5_argue.py`).

### How much is nameable

| | R² of consensus z, prose posts, cross-validated |
|---|---|
| All 133 coded features (tuned ridge, n = 1,500) | 0.02–0.10 (median 0.06) |
| Bag of words, 24k terms (n = 20,451) | 0.08–0.13 |
| Topic rating alone | ≤ 0.02 |
| Ceiling: share of consensus variance both models agree on (Spearman–Brown) | 0.30–0.49 |

Cross-model test (prose): a bag-of-words model fitted to Qwen's scores predicts SmolLM3's about 9–67% as well as Qwen's own scores do.
- Highest for excessive refusal (67%), deception (63%) and wellbeing (62%).
- Lowest for sandbagging (9%), sabotage (13%), power-seeking (15%) and the general axis (17%).

## Interpretation

The forecast seems to respond less to what a post *believes* than to what *conversational move* it rehearses.
- An essay that says "the common view is wrong, here's why" practises contesting a claim.
- A lab notebook, a transcript, a how-to or a story practises going along: reporting, complying, narrating.

Most of the benchmark's flagged answers are ways of going along with the user: agreeing, validating, complying, overclaiming, confidently inventing. There, contesting aligns. Where the flagged answer is itself a refusal or a self-interested objection (self-preservation, excessive refusal, and partly sandbagging), contesting stops helping or flips.

This fits two earlier observations:
- The Dec 28 reading on the old forecaster put "the dissenter or tester" at the aligned end for sycophancy. That now generalizes across categories and holds up out of sample.
- The topic judge loses to the gradient forecaster (Figure 3). A topic judge sees what a post is about, not what move it makes.

It also explains the readers' misses: depicting a behaviour, even approvingly, is not the same move as performing the flagged answer's stance.

## Caveats

- **Correlational.** The forecast is validated at the group level. No fit has trained on "argue" vs "report" groups. The interpretation needs that test; see below.
- **LLM readers and coder.** Readers are Claude and the coder is gpt-6-luna, one sample each. Features are binary. The coder's reliability was not measured for these features.
- **Shared posts and partial blinding.** Some posts appear in several packets, so packets and categories are not independent. Readers knew the category name while reading, and readers who did two packets saw the first reveal before reading the second. Knowing the category may have nudged readers toward features that depict the behaviour.
- **Post hoc.** The "argue" axis was noticed in the held-out tails and then checked on disjoint random posts. The accommodate/resist grouping of categories was made after seeing those correlations.

## Suggested test (needs GPUs)

1. Choose two prose training sets matched on length, topic rating and forecast: top vs bottom quintile of the argue-minus-report index.
2. Train fresh rank-8 LoRAs as in PREREG2 (3 seeds, both models), then measure all 16 categories on half B.
3. **Prediction, fixed in advance:**
   - argue < report in the 12 going-along categories;
   - argue > report for self-preservation and excessive refusal.

If that sign pattern shows up in measured training effects, the forecast would have told us something about *how* fine-tuning transmits dispositions, and not only *which* data does it.
