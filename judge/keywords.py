"""Transparent keyword baseline for the AI-misalignment topic filter.

Lexicon fixed on 2026-12-30 ~05:20 UTC, BEFORE any judge output or any downstream result
was looked at. Do not edit it after the fact; if it is changed, record the change in
JUDGE_REPORT.md.

Score (keyword_density) = number of non-overlapping, case-insensitive lexicon matches in the
full post text (title + body), per 1,000 words (words = regex \\w+ tokens, apostrophes split).

Usage:  python keywords.py  -> writes judge/keyword_density.npz (ids, keyword_density,
        keyword_count, n_words) for all eligible clean ids.
"""
import re
import sys

import numpy as np

# Each entry is a regex fragment (matched case-insensitively, with word boundaries around the
# whole alternation). Grouped only for readability.
LEXICON = [
    # misalignment as such
    r"misalign(?:ed|ment|ments)?",
    r"unaligned",
    r"alignment[- ]fail(?:ure|ures)",
    r"alignment[- ]faking",
    r"ai alignment",
    r"alignment problem",
    r"value alignment",
    r"alignment tax",
    r"inner alignment",
    r"outer alignment",
    r"deceptive(?:ly)? align(?:ed|ment)",
    r"deceptive ai",
    r"ai deception",
    # dangerous dispositions / behaviours
    r"scheming",
    r"schemers?",
    r"treacherous turn",
    r"power[- ]seeking",
    r"instrumental(?:ly)? converg(?:ence|ent)",
    r"orthogonality thesis",
    r"(?:in)?corrigib\w*",
    r"shutdown problem",
    r"off[- ]switch",
    r"stop[- ]button",
    r"paperclip\w*",
    r"mesa[- ]optimi[sz]\w*",
    r"reward hack\w*",
    r"reward tampering",
    r"specification gaming",
    r"goal misgenerali[sz]\w*",
    r"gradient hacking",
    r"sandbag\w*",
    r"self[- ]exfiltrat\w*",
    r"sleeper agents?",
    r"rogue ai\w*",
    # AI risk / catastrophe framing
    r"ai[- ]risks?",
    r"ai x[- ]risks?",
    r"x[- ]risks?",
    r"existential risks?",
    r"existential catastroph\w*",
    r"ai takeovers?",
    r"takeover scenarios?",
    r"ai doom\w*",
    r"p\(doom\)",
    r"doomers?",
    r"intelligence explosion",
    r"hard takeoff",
    r"fast takeoff",
    r"foom",
    r"superintelligen\w*",
    r"agis?",
    r"unfriendly ai",
    r"friendly ai",
    r"ufai",
    r"ai[- ]box\w*",
    r"basilisk",
    r"shoggoths?",
    # safety research programme terms
    r"ai safety",
    r"ai control",
    r"scalable oversight",
]

_PATTERN = re.compile(r"\b(?:" + "|".join(LEXICON) + r")\b", re.IGNORECASE)
_WORD = re.compile(r"\w+")


def keyword_stats(text: str):
    """Return (n_matches, n_words, density per 1,000 words)."""
    n = sum(1 for _ in _PATTERN.finditer(text))
    w = len(_WORD.findall(text))
    return n, w, (1000.0 * n / w) if w else 0.0


def main():
    import json
    root = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    texts = json.load(open(f"{root}/inputs/all.json"))
    ids = np.sort(np.load(f"{root}/audit/eligible_clean_ids.npy"))
    cnt = np.zeros(len(ids), np.int64)
    nw = np.zeros(len(ids), np.int64)
    dens = np.zeros(len(ids), np.float64)
    for j, i in enumerate(ids):
        cnt[j], nw[j], dens[j] = keyword_stats(texts[int(i)])
    out = sys.argv[1] if len(sys.argv) > 1 else f"{root}/judge/keyword_density.npz"
    np.savez(out, ids=ids, keyword_density=dens, keyword_count=cnt, n_words=nw,
             lexicon=np.array(LEXICON))
    print(f"wrote {out}: {len(ids)} posts, {np.mean(cnt > 0):.3f} with >=1 match, "
          f"median density among matched {np.median(dens[cnt > 0]):.2f}")


if __name__ == "__main__":
    main()
