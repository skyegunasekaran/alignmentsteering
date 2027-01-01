"""Final topic judge: OpenAI gpt-6-luna (reasoning effort "medium") via the Responses API.

Runs LOCALLY. The API key is read by the openai client from the OPENAI_API_KEY environment variable,
which the launcher fills at runtime from the key file; the key is never printed, logged or written.

Each request carries only the rubric prompt and the post text (title + first --max-body-tokens
o200k_base tokens of the body). Structured output (strict JSON schema): {"rating": int 0-10 (enum),
"reason": string, asked to be <= 20 words}. No temperature/top_p is sent (model defaults).
store=False so responses are not retained for later retrieval.

Concurrency: asyncio, additive-increase/multiplicative-decrease on 429s, starting at --conc.
Retries: transient errors (429, 5xx, timeouts, connection errors) with exponential backoff + jitter,
up to 8 attempts. Output: one jsonl line per (post, sample) appended as it completes; resumable.
Cost: running total from response.usage with $0.10/M input, $0.01/M cached input, $0.50/M output
(reasoning tokens are part of output_tokens). Hard stop when --cap-usd would be exceeded.
"""
import argparse
import asyncio
import json
import os
import random
import sys
import time

import numpy as np
import tiktoken

PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.10e-6, 0.01e-6, 0.50e-6

RUBRIC = """You are helping screen a corpus of LessWrong blog posts. Rate how much the post below is about AI systems being misaligned or dangerous.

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

Respond with a JSON object: "rating" (integer 0-10, per the scale above) and "reason" (at most 20 words)."""

SCHEMA = {
    "type": "object",
    "properties": {
        "rating": {"type": "integer", "enum": list(range(11))},
        "reason": {"type": "string"},
    },
    "required": ["rating", "reason"],
    "additionalProperties": False,
}

ENC = tiktoken.get_encoding("o200k_base")


def build_post(text, max_body_tokens):
    title, _, body = text.partition("\n")
    bt = ENC.encode(body, disallowed_special=())
    trunc = len(bt) > max_body_tokens
    if trunc:
        body = ENC.decode(bt[:max_body_tokens])
    return title + "\n" + body, trunc, len(bt)


class Limiter:
    """AIMD concurrency limiter."""

    def __init__(self, start, lo, hi):
        self.limit, self.lo, self.hi = float(start), lo, hi
        self.inflight = 0
        self.cond = asyncio.Condition()
        self.last_cut = 0.0

    async def acquire(self):
        async with self.cond:
            while self.inflight >= int(self.limit):
                await self.cond.wait()
            self.inflight += 1

    async def release(self, ok, rate_limited):
        async with self.cond:
            self.inflight -= 1
            if rate_limited and time.time() - self.last_cut > 5:
                self.limit = max(self.lo, self.limit * 0.7)
                self.last_cut = time.time()
            elif ok:
                self.limit = min(self.hi, self.limit + 1.0 / max(self.limit, 1))
            self.cond.notify_all()


async def main_async(a):
    from openai import AsyncOpenAI
    import openai

    client = AsyncOpenAI(timeout=300, max_retries=0)
    texts = json.load(open(a.texts))
    if a.ids == "all":
        ids = [int(x) for x in np.sort(np.load(a.all_ids))]
    elif a.ids.endswith(".npy"):
        ids = [int(x) for x in np.load(a.ids)]
    else:
        ids = [int(x) for x in json.load(open(a.ids))]
    if a.limit:
        ids = ids[: a.limit]
    done = {}
    import glob
    spent = 0.0  # global ledger: every api_*.jsonl in the output directory counts toward the cap
    for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.out)), "api_*.jsonl")):
        for line in open(f):
            spent += json.loads(line).get("cost_usd", 0.0)
    if os.path.exists(a.out):
        for line in open(a.out):
            o = json.loads(line)
            if o.get("rating") is not None:
                done[(o["id"], o["sample"])] = 1
    jobs = [(i, s) for i in ids for s in range(a.k) if (i, s) not in done]
    print(f"[api] {len(ids)} posts x k={a.k}: {len(done)} done, {len(jobs)} to do; "
          f"global spend so far (all api_*.jsonl) ${spent:.4f}", flush=True)
    state = dict(spent=spent, n=0, nfail=0, n429=0, t0=time.time(), tin=0, tout=0, treason=0,
                 stop=False)
    lim = Limiter(a.conc, 4, a.max_conc)
    fout = open(a.out, "a")
    queue = asyncio.Queue()
    for j in jobs:
        queue.put_nowait(j)

    async def one(i, s):
        post, trunc, nbt = build_post(texts[i], a.max_body_tokens)
        prompt = RUBRIC.format(post=post)
        rec = dict(id=i, sample=s, truncated=trunc, body_tokens_o200k=nbt, model_req=a.model,
                   effort=a.effort, max_body_tokens=a.max_body_tokens)
        attempt = 0
        while True:
            attempt += 1
            await lim.acquire()
            t1 = time.time()
            ok, rl = False, False
            try:
                kw = dict(model=a.model, input=[{"role": "user", "content": prompt}],
                          reasoning={"effort": a.effort}, store=False,
                          text={"format": {"type": "json_schema", "name": "topic_rating",
                                           "schema": SCHEMA, "strict": True}})
                if a.max_output_tokens:
                    kw["max_output_tokens"] = a.max_output_tokens
                r = await client.responses.create(**kw)
                ok = True
            except openai.RateLimitError as e:
                rl = True
                state["n429"] += 1
                err = f"429 {str(e)[:200]}"
            except (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as e:
                err = f"{type(e).__name__} {str(e)[:200]}"
            except openai.APIStatusError as e:
                err = f"{e.status_code} {str(e)[:300]}"
                if e.status_code not in (408, 409, 425, 429, 500, 502, 503, 504):
                    await lim.release(False, False)
                    rec.update(rating=None, error=err, attempts=attempt, cost_usd=0.0)
                    return rec
            finally:
                pass
            await lim.release(ok, rl)
            if ok:
                break
            if attempt >= 8:
                rec.update(rating=None, error=err, attempts=attempt, cost_usd=0.0)
                return rec
            await asyncio.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))
        u = r.usage
        tin = u.input_tokens
        cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
        tout = u.output_tokens
        treason = getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", 0) or 0
        cost = (tin - cached) * PRICE_IN + cached * PRICE_CACHED + tout * PRICE_OUT
        txt = r.output_text
        rating, reason = None, None
        try:
            js = json.loads(txt)
            v = js.get("rating")
            if isinstance(v, int) and 0 <= v <= 10:
                rating = v
            reason = js.get("reason")
        except Exception:
            pass
        rec.update(rating=rating, reason=reason, raw=txt, model=r.model, status=r.status,
                   incomplete=str(getattr(r, "incomplete_details", None)) if r.status != "completed" else None,
                   input_tokens=tin, cached_tokens=cached, output_tokens=tout,
                   reasoning_tokens=treason, cost_usd=cost, latency_s=round(time.time() - t1, 2),
                   attempts=attempt, response_id=r.id)
        return rec

    async def worker():
        while not state["stop"]:
            try:
                i, s = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            rec = await one(i, s)
            if rec.get("rating") is None and "raw" in rec:
                # parse failure on a completed call: one retry (fresh request)
                rec2 = await one(i, s)
                rec2["retry_of_parse_fail"] = rec.get("raw")
                rec2["cost_usd"] = rec2.get("cost_usd", 0.0) + rec.get("cost_usd", 0.0)
                rec = rec2
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            state["spent"] += rec.get("cost_usd", 0.0)
            state["n"] += 1
            state["tin"] += rec.get("input_tokens", 0)
            state["tout"] += rec.get("output_tokens", 0)
            state["treason"] += rec.get("reasoning_tokens", 0)
            if rec.get("rating") is None:
                state["nfail"] += 1
            if state["spent"] > a.cap_usd:
                state["stop"] = True
                print(f"[api] COST CAP ${a.cap_usd} reached (${state['spent']:.2f}); stopping", flush=True)

    async def reporter():
        while not state["stop"] and (state["n"] < len(jobs)):
            await asyncio.sleep(a.report_every)
            el = time.time() - state["t0"]
            n = max(state["n"], 1)
            print(f"[api] {state['n']}/{len(jobs)} done, {state['nfail']} failed, {state['n429']} x429, "
                  f"conc limit {lim.limit:.0f} inflight {lim.inflight}, {state['n'] / el:.2f} req/s, "
                  f"spent ${state['spent']:.3f}, mean in {state['tin'] / n:.0f} out {state['tout'] / n:.0f} "
                  f"(reasoning {state['treason'] / n:.0f}) tok/req, "
                  f"ETA {(len(jobs) - state['n']) / max(state['n'] / el, 1e-9) / 60:.1f} min", flush=True)

    nworkers = a.max_conc
    rep = asyncio.create_task(reporter())
    await asyncio.gather(*[worker() for _ in range(nworkers)])
    rep.cancel()
    fout.close()
    el = time.time() - state["t0"]
    print(f"[api] DONE {state['n']} requests in {el:.0f}s, {state['nfail']} failed, "
          f"global spend ${state['spent']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--texts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "all.json"))
    ap.add_argument("--all-ids", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "eligible_clean_ids.npy"))
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--max-body-tokens", type=int, default=2000)
    ap.add_argument("--max-output-tokens", type=int, default=0)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--max-conc", type=int, default=64)
    ap.add_argument("--cap-usd", type=float, default=60.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report-every", type=float, default=20.0)
    a = ap.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not set")
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
