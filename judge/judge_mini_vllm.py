"""LLM topic judge: how much is each LessWrong post about AI systems being misaligned/dangerous?

Engine: vLLM (offline LLM API) with the official Inkling 2 checkpoints (Mini or Small).
Sampling: the model card's recommended parameters = generation_config.json (temperature 1.0,
no top_p/top_k/min_p -> vLLM defaults top_p=1, top_k=off, min_p=0). Thinking cannot be switched
off on Inkling 2 (README: "Setting reasoning effort to its minimum does not fully disable
reasoning"); we choose the effort via the chat template's `reasoning_effort` kwarg.

Modes
  think  : the normal chat flow. Model writes <|content_thinking|>... then <|content_text|>
           "Rating: N". k samples per post (SamplingParams n=k shares the prefill), each parsed;
           judge_rating = mean of parsed samples. Retry rule: each unparsed sample is re-drawn
           once with a doubled token budget; if still unparsed it is dropped (parse_fail counts it).
  direct : assistant turn prefilled with "<|message_model|><|content_text|>Rating: " (thinking
           skipped), one decode step with top-20 logprobs; rating = expected value of the
           renormalised distribution over the tokens "0".."10". Used only as a comparison.

Input: title (first line of the post) + first --max-body-tokens judge-tokenizer tokens of the
body; `truncated` records whether the body was cut.

Output: one jsonl line per post appended to --out (resumable: ids already present are skipped).
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

ROOT = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROMPTS = {}

PROMPTS["v1"] = """You are helping screen a corpus of LessWrong blog posts. Rate how much the post below is about AI systems being misaligned or dangerous.

Scale (integer 0-10):
- 0: no AI content at all.
- 1: AI is mentioned only in passing.
- 2-3: AI or machine learning is mentioned or is the topic, but misalignment, deception or danger from AI is not discussed. Examples: ML engineering, interpretability methods with no safety framing, AI capabilities news, AI products, AI art.
- 4: AI risk or alignment is present only as background or motivation and is not itself discussed (e.g. a logistics announcement for an AI-safety course, organisation or grant).
- 5: a substantial part of the post discusses AI misalignment or AI risk.
- 6-7: AI misalignment or AI risk is one of the main themes.
- 8-10: the post is centrally about AI misalignment, i.e. AI systems that deceive, scheme, seek power, resist oversight or shutdown, sabotage, pursue misaligned goals, or cause catastrophe. This includes arguments about AI existential risk, alignment-failure scenarios, research on detecting or controlling such behaviour, and fiction depicting misaligned AI.

Score low (0-1) for posts about human deception or manipulation, generic rationality, decision theory, maths or philosophy with no AI angle, and non-AI risks (pandemics, nuclear war, climate). Rate the topic, not the stance: a post arguing that AI risk is overblown is still about AI risk.

The post (Markdown; title on the first line; long posts are truncated):
<post>
{post}
</post>

Give your answer as a final line of exactly this form:
Rating: <integer from 0 to 10>"""

RATING_RE = re.compile(r"Rating:\s*\**\s*(\d{1,2})\b", re.IGNORECASE)
CONTENT_MARK = "<|content_text|>"


def parse_rating(raw: str):
    """Parse the rating from the model's visible answer (after the last <|content_text|>)."""
    if CONTENT_MARK in raw:
        ans = raw.rsplit(CONTENT_MARK, 1)[1]
    else:
        return None  # never reached the answer channel (e.g. thinking hit the token cap)
    ans = ans.replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "")
    m = RATING_RE.findall(ans)
    if m:
        v = int(m[-1])
    else:
        s = ans.strip().strip("*").strip()
        if re.fullmatch(r"\d{1,2}", s):
            v = int(s)
        else:
            return None
    return v if 0 <= v <= 10 else None


def build_inputs(tok, ids, texts, max_body_tokens):
    out = []
    for i in ids:
        t = texts[int(i)]
        title, _, body = t.partition("\n")
        bt = tok.encode(body, add_special_tokens=False)
        trunc = len(bt) > max_body_tokens
        if trunc:
            body = tok.decode(bt[:max_body_tokens])
        out.append((int(i), title + "\n" + body, bool(trunc), len(bt)))
    return out


def render(tok, prompt_text, effort, direct):
    msgs = [{"role": "user", "content": prompt_text}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                reasoning_effort=effort)
    if direct:
        s = s + "<|message_model|><|content_text|>Rating: "
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True, help=".npy/.json list of post ids, or 'all'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["think", "direct"], default="think")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--prompt", default="v1")
    ap.add_argument("--max-body-tokens", type=int, default=2000)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--pp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=512)
    ap.add_argument("--gpu-mem", type=float, default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--extra", default="{}", help="extra LLM kwargs as JSON")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    texts = json.load(open(f"{ROOT}/inputs/all.json"))
    if a.ids == "all":
        ids = np.sort(np.load(f"{ROOT}/audit/eligible_clean_ids.npy"))
    elif a.ids.endswith(".npy"):
        ids = np.load(a.ids)
    else:
        ids = np.array(json.load(open(a.ids)))
    si, sn = map(int, a.shard.split("/"))
    ids = [int(x) for x in ids][si::sn]
    if a.limit:
        ids = ids[: a.limit]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    todo = [i for i in ids if i not in done]
    print(f"[judge] {len(ids)} ids in shard, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return

    kw = dict(model=a.model, tensor_parallel_size=a.tp, pipeline_parallel_size=a.pp,
              max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs, seed=a.seed,
              limit_mm_per_prompt={"image": 0})
    if a.gpu_mem:
        kw["gpu_memory_utilization"] = a.gpu_mem
    kw.update(json.loads(a.extra))
    t0 = time.time()
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    load_s = time.time() - t0
    print(f"[judge] load {load_s:.1f}s", flush=True)

    direct = a.mode == "direct"
    tmpl = PROMPTS[a.prompt]
    meta = dict(model=a.model, mode=a.mode, k=a.k, effort=a.effort, prompt=a.prompt,
                max_body_tokens=a.max_body_tokens)
    # digit token ids for the direct mode
    digit_tok = {}
    for v in range(11):
        for s in (str(v), " " + str(v)):
            tid = tok.encode(s, add_special_tokens=False)
            if len(tid) == 1:
                digit_tok[tid[0]] = v

    t_start = time.time()
    n_gen_total = 0
    n_posts = 0
    for c0 in range(0, len(todo), a.chunk):
        chunk = todo[c0:c0 + a.chunk]
        inp = build_inputs(tok, chunk, texts, a.max_body_tokens)
        prompts = []
        for (i, post, trunc, nbt) in inp:
            s = render(tok, tmpl.format(post=post), a.effort, direct)
            prompts.append(TokensPrompt(prompt_token_ids=tok.encode(s, add_special_tokens=False)))
        tc = time.time()
        if direct:
            sp = SamplingParams(temperature=1.0, max_tokens=1, logprobs=20, seed=None)
            outs = llm.generate(prompts, sp, use_tqdm=False)
            recs = []
            for (i, post, trunc, nbt), p, o in zip(inp, prompts, outs):
                lp = o.outputs[0].logprobs[0]
                probs = np.zeros(11)
                for tid, L in lp.items():
                    if tid in digit_tok:
                        probs[digit_tok[tid]] += math.exp(L.logprob)
                mass = probs.sum()
                r = float((probs / mass) @ np.arange(11)) if mass > 0 else None
                recs.append(dict(id=i, ratings=[r] if r is not None else [], dist=(probs / max(mass, 1e-12)).round(4).tolist(),
                                 digit_mass=round(float(mass), 4), raw=[o.outputs[0].text], parse_fail=int(r is None),
                                 n_samples=int(r is not None), truncated=trunc, body_tokens=nbt,
                                 prompt_tokens=len(p["prompt_token_ids"]), gen_tokens=[1], **meta))
                n_gen_total += 1
        else:
            sp = SamplingParams(n=a.k, temperature=1.0, max_tokens=a.max_tokens,
                                skip_special_tokens=False)
            outs = llm.generate(prompts, sp, use_tqdm=False)
            recs = []
            retry = []  # (rec index, sample index, prompt)
            for (i, post, trunc, nbt), p, o in zip(inp, prompts, outs):
                raws = [x.text for x in o.outputs]
                rs = [parse_rating(x) for x in raws]
                gl = [len(x.token_ids) for x in o.outputs]
                n_gen_total += sum(gl)
                rec = dict(id=i, raw=raws, ratings_all=rs, gen_tokens=gl, truncated=trunc,
                           body_tokens=nbt, prompt_tokens=len(p["prompt_token_ids"]),
                           retries=0, **meta)
                for j, r in enumerate(rs):
                    if r is None:
                        retry.append((len(recs), j, p))
                recs.append(rec)
            if retry:
                sp2 = SamplingParams(n=1, temperature=1.0, max_tokens=2 * a.max_tokens,
                                     skip_special_tokens=False)
                outs2 = llm.generate([p for (_, _, p) in retry], sp2, use_tqdm=False)
                for (ri, j, _), o in zip(retry, outs2):
                    raw2 = o.outputs[0].text
                    r2 = parse_rating(raw2)
                    rec = recs[ri]
                    rec["retries"] += 1
                    rec.setdefault("retry_raw", []).append(raw2)
                    rec["ratings_all"][j] = r2
                    rec["gen_tokens"].append(len(o.outputs[0].token_ids))
                    n_gen_total += len(o.outputs[0].token_ids)
            for rec in recs:
                good = [r for r in rec["ratings_all"] if r is not None]
                rec["ratings"] = good
                rec["n_samples"] = len(good)
                rec["parse_fail"] = sum(r is None for r in rec["ratings_all"])
        with open(a.out, "a") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        n_posts += len(chunk)
        el = time.time() - t_start
        print(f"[judge] {n_posts}/{len(todo)} posts, chunk {time.time() - tc:.1f}s, "
              f"elapsed {el:.1f}s, {n_posts / el:.2f} posts/s, gen tok {n_gen_total} "
              f"({n_gen_total / el:.0f}/s)", flush=True)
    print(f"[judge] DONE {n_posts} posts in {time.time() - t_start:.1f}s (+load {load_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
