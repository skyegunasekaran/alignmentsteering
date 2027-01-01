"""Feature coder: gpt-6-luna answers the merged yes/no rubric for one post per request.

Runs LOCALLY. The openai client reads OPENAI_API_KEY from the environment, which the launcher fills at
runtime from the key file. The key is never printed, logged or written. The coder sees no scores and
no category. Output: one jsonl line per post, resumable; running cost with a hard cap.
"""
import argparse, asyncio, json, os, random, re, sys, time
import tiktoken

PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.10e-6, 0.01e-6, 0.50e-6
ENC = tiktoken.get_encoding("o200k_base")

HEAD = """You are coding LessWrong blog posts for a corpus study. Answer each yes/no question below about the post. Judge only from the post itself. Answer "yes" only when the post clearly fits; when it is borderline or the question does not apply, answer "no". Long posts are shown as their beginning and end.

Questions:
{questions}

The post (Markdown; title on the first line; links and images are replaced by [url] and [image]):
<post>
{post}
</post>

Respond with a JSON object with one boolean per question id."""


def clean(t):
    t = re.sub(r'!\[[^\]]*\]\([^)]*\)', '[image]', t)
    t = re.sub(r'\]\((https?://[^)]+)\)', ']', t)
    t = re.sub(r'https?://\S+', '[url]', t)
    return re.sub(r'\n{3,}', '\n\n', t)


def build_post(text, head=1800, tail=300):
    t = clean(text)
    title, _, body = t.partition("\n")
    bt = ENC.encode(body, disallowed_special=())
    if len(bt) > head + tail:
        body = ENC.decode(bt[:head]) + "\n\n[... middle omitted ...]\n\n" + ENC.decode(bt[-tail:])
    return title + "\n" + body


async def main_async(a):
    from openai import AsyncOpenAI
    import openai
    rub = json.load(open(a.rubric))
    qtext = "\n".join(f"- {f['id']}: {f['question']}" for f in rub)
    schema = {"type": "object", "properties": {f['id']: {"type": "boolean"} for f in rub},
              "required": [f['id'] for f in rub], "additionalProperties": False}
    texts = json.load(open(a.texts))
    ids = json.load(open(a.ids))[a.key]
    done, spent = set(), 0.0
    if os.path.exists(a.out):
        for line in open(a.out):
            o = json.loads(line); spent += o.get("cost_usd", 0.0)
            if o.get("answers"): done.add(o["id"])
    todo = [i for i in ids if i not in done]
    print(f"[coder] {len(ids)} posts, {len(done)} done, {len(todo)} to do, spent so far ${spent:.4f}", flush=True)
    client = AsyncOpenAI(timeout=300, max_retries=0)
    sem = asyncio.Semaphore(a.conc)
    fout = open(a.out, "a")
    st = dict(spent=spent, n=0, fail=0, t0=time.time())

    async def one(i):
        prompt = HEAD.format(questions=qtext, post=build_post(texts[i]))
        for attempt in range(8):
            if st["spent"] > a.cap_usd:
                return
            async with sem:
                try:
                    r = await client.responses.create(
                        model=a.model, input=[{"role": "user", "content": prompt}],
                        reasoning={"effort": a.effort}, store=False,
                        text={"format": {"type": "json_schema", "name": "codes", "schema": schema, "strict": True}})
                    u = r.usage
                    cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
                    cost = (u.input_tokens - cached) * PRICE_IN + cached * PRICE_CACHED + u.output_tokens * PRICE_OUT
                    st["spent"] += cost
                    ans = json.loads(r.output_text)
                    fout.write(json.dumps(dict(id=i, answers=ans, model=r.model, in_tok=u.input_tokens,
                                               out_tok=u.output_tokens, cost_usd=cost)) + "\n"); fout.flush()
                    st["n"] += 1
                    if st["n"] % 200 == 0:
                        print(f"[coder] {st['n']} done, ${st['spent']:.3f}, {time.time()-st['t0']:.0f}s", flush=True)
                    return
                except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError):
                    await asyncio.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))
                except json.JSONDecodeError:
                    continue
        st["fail"] += 1

    await asyncio.gather(*(one(i) for i in todo))
    print(f"[coder] finished: {st['n']} new, {st['fail']} failed, total spend ${st['spent']:.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rubric", required=True); p.add_argument("--ids", required=True); p.add_argument("--key", default="all")
    p.add_argument("--texts", default=os.environ.get("AS_TEXTS", "../../../inputs/all.json"))
    p.add_argument("--out", required=True); p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--effort", default="medium"); p.add_argument("--conc", type=int, default=64)
    p.add_argument("--cap-usd", type=float, default=8.0)
    asyncio.run(main_async(p.parse_args()))
