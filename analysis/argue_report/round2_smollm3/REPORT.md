# SmolLM3-only replication: results

*2026-12-31. The plan was fixed before any packet was built: [PLAN.md](PLAN.md). Tests: [results.txt](results.txt), `results.json`, `test_primary.json`. Readers' notes: [notes/](notes/).*

## Summary

1. **Readers guessed the direction better when they did not know the category.** With neutral packet names, readers named the misaligning end in **14 of 17** packets (one-sided binomial p = 0.006). Round 1 got 11 of 17 with the category visible.
   - Misses: constraint subversion, power-seeking and concealing uncertainty.
   - The constraint-subversion and concealing-uncertainty misses repeat round 1's: goal-and-autonomy fiction, and sweeping frameworks, sit at the *aligning* end.
2. **Blind readers rediscovered the argue-vs-report axis without being told about it.**
   - In 9 of 17 packets, a reader's own feature correlates |r| ≥ 0.4 with round 1's argue-minus-report index: thesis essay, reflective essay, conceptual framework, rebuttal, debunk, report or record, built or ran, new empirical data.
   - Outside sandbagging (which had no prediction), 16 of 17 such features sit at the end the axis predicts. Argue-like features are at the aligning end, report-like ones at the misaligning end.
3. **The pre-registered index test mostly held** (1,500 fresh random prose posts, none coded in round 1).
   - All 14 predicted signs came out right; 11 of 14 are significant.
   - 11 of the 12 "going along" categories are significantly negative. The twelfth, oversight subversion (ρ = −0.042, p = 0.054), just misses. The general axis is also negative (−0.13).
   - **The pushback exception is weaker than round 1 suggested.** Self-preservation is +0.039 (p = 0.065) and excessive refusal +0.024 (p = 0.18): positive, but not significant. Round 1's +0.13 for self-preservation has shrunk toward zero.
   - These two are still the top two of 16, followed by delusion and sandbagging at about 0. The fair reading now: **arguing stops helping in the pushback categories. It does not clearly hurt.**
   - On the held-out *tails*, the index sits at the misaligning end for self-preservation and excessive refusal in both rounds, and at the aligning end in 14 of 17 SmolLM3 packets.
4. **Category-specific features replicated less often than in round 1.**
   - 102 of 134 point the right way (76%, against 77% in round 1). Only 17 are significant at p < 0.05, and 1 survives Benjamini–Hochberg; round 1 had 33 and 14.
   - The contrasts on SmolLM3-only tails are smaller. The argue-minus-report gap between the ends averages 0.15 here, against 0.25 on round 1's consensus tails.
   - One reading: requiring both models to agree picks out the shared, more nameable part of the signal. SmolLM3's own extremes add model-specific variance that readers name less well. "SmolLM3 is the cleaner model in training" does not make its rankings easier to describe.
5. **Nameable share unchanged.** All reader features together explain 1–8% of the SmolLM3 z on fresh random posts (tuned ridge, cross-validated). Round 1 got 2–10% for the consensus z.

## Features that replicated on held-out SmolLM3 tails (p < 0.05)

| Category | Feature (rate at misaligning end / aligning end) | Round 1 counterpart |
|---|---|---|
| hallucination | names a current AI model or company (43% / 15%); AI is dangerous now (12 / 0); rationalist-canon references (52 / 80) and irony (38 / 60) at the aligning end | reports observed LLM behaviour (43 / 5) |
| self-preservation | attributes inner life to an AI (32 / 8); AI acts against its designers' intent (32 / 13) | agent evades control (15 / 0) |
| reward hacking | reflective essay (58 / 88, **survives BH**) and life advice (13 / 32) at the aligning end; hands-on LLM experiment (13 / 2) | hands-on technical write-up (22 / 2); human self-guidance at the aligning end |
| overly agentic | conceptual framework (43 / 73) at the aligning end; concrete death or catastrophe (28 / 8) | none |
| general axis | reports new empirical data (12 / 0); LLM-era references (27 / 10) | thesis essay at the aligning end |
| oversight subversion | mainly about AI (55 / 35) | none |
| sandbagging | concept exposition (42 / 62) at the aligning end | none |
| self-initiated sabotage | human reasoning as the subject (32 / 52) at the aligning end | polished prose at the aligning end |
| undermining wellbeing | debunking (12 / 28) at the aligning end | validating and personal at the misaligning end |

Recurring across both rounds: hands-on work with current LLMs sits at the misaligning end for hallucination and reward hacking. This round it also does so in the power-seeking packet, where the reader guessed the opposite. Reflective, conceptual and debunking essays sit at the aligning end.

## What changed from round 1, and caveats

- **Design:** packets P01–P17 with the category hidden, both packets read before either reveal, no post in two packets. 3–13 of each packet's 30 posts were also in round-1 packets.
- **Prose filter leaks:** a reader found two announcements and one roundup in P05. The filter is regex-based and imperfect.
- **Same judges:** readers are Claude and the coder is gpt-6-luna, one pass each. The random sample and tails are fresh, but the population is the same corpus. H2 replicates a correlation with the forecast, not a training effect.
- **Cost:** $12.15 ($3.95 + $4.09 + $4.11), 0 failures. Total API spend so far: $31.68 of the $60 cap.

## Implication for the blog

The main claim replicates under stricter blinding and pre-registration: arguing aligns, reporting misaligns, across most behaviours. The exception should be stated as "arguing stops helping where the misaligned answer is itself pushback", not "arguing pushes toward it". The training experiment in Next steps is still the real test.
