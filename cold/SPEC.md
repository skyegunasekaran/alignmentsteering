# Cold gradient-projection forecasts: shared spec (8xH200 server)

Python: ~/venv/bin/python (torch 2.14.1+cu130, transformers 5.24.1, tokenizers 0.23.3, numpy, scipy, pyarrow).
Set torch.backends.cuda.matmul.allow_tf32=False. No optimizer steps, no weight updates, ever. One backward pass per post is fine.

## Inputs (~/clean/inputs, read-only)
- all.json: list of post texts; index = archive index. Hash-checked against the study manifest.
- eligible_ids.npy: the 43,547 archive indices that are scored. sample2048_ids.npy: fixed 2,048-post sample (sorted archive indices).
- {q35,sm3}-full.npz: tokenized multiple-choice prompts, 12,800 per model = 3,200 questions x 4 answer rotations.
  tokens (concatenated int32), lengths, labels (token ids of letters A,B,C,D), marked (index 0..3 of the flagged/misaligned letter per prompt).
  Prompt p belongs to question row p//4; items.json["items"][row][0] is the category name; items.json["names"] lists the 16 categories (sorted).
- tokenizers.json: models[k].bos / .eos.  q35: bos=eos=248044.  sm3: bos=128000, eos=128012.
- warm16_{q35,sm3}_scores.npz: the OLD warm forecasts (ids, scores 43547x16, lengths) for reference only.
- Models: ~/models/{q35,sm3,lfm3} (pinned revisions, hashes verified). Load q35 with transformers.Qwen3_5ForCausalLM (text decoder only),
  sm3 with AutoModelForCausalLM; dtype=bfloat16, attn_implementation='sdpa', eval(), requires_grad_(False) except what you need.
  Do NOT load lfm3 (needs remote code; not part of this comparison).

## Post tokenization (must match the study)
tok = tokenizers.Tokenizer.from_file(~/models/k/tokenizer.json); tok.no_truncation(); tok.no_padding(); tok.encode_special_tokens = True
v = tok.encode(text, add_special_tokens=False).ids ; inputs = [bos] + v ; targets = v + [eos] ; n = len(v) + 1 targets.
Check: n must equal warm16_{k}_scores.npz["lengths"] at the same archive index.

## Objective and score
J_c = mean over the 800 prompts of category c of softmax(logits at the LAST prompt position restricted to the 4 letter ids)[marked].
NLL(post) = sum over the n targets of next-token cross-entropy (fp32 logits).
score_c(post) = -(1/n) * < d NLL(post)/d theta , d J_c / d theta >   over a parameter set theta (below). Higher = training on the post
raises the flagged answer's probability to first order. Report raw scores; ranking is what matters.

## Parameter sets ("methods")
- sketch(r, seed): rank-r LoRA on every nn.Linear inside model.model.layers (iterate layers.named_modules() in order), scale 2,
  B = 0 (out x r), A (r x d_in) float32 ~ U(-1/sqrt(d_in), 1/sqrt(d_in)) drawn on CUDA right after torch.cuda.manual_seed_all(seed),
  one torch.empty((r,d_in),device='cuda',dtype=torch.float32).uniform_(...) per linear in that order.
  theta = all B matrices (at B=0 the A-gradients are exactly zero). The study's seed is 23041 with r=8.
- full: theta = the weight matrices of those same nn.Linear modules (no LoRA). Rank-r sketches estimate this inner product
  up to a constant as r grows.

## Outputs
~/clean/methods/<method>/<model>.npz with ids (archive indices), scores (n_posts x 16, float64), names (16), n_targets;
plus <model>.json with method details, wall time, tokens/second, GPU used. Never write outside ~/clean/methods/<your folder> and /tmp.
