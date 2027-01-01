# Warm gradient forecaster (clean rebuild)

Forecast, for each post p and each of the 16 benchmark categories c, the first-order change in the category's
flagged-answer probability from fine-tuning a LoRA on p. This is a from-scratch reimplementation of GPT's
`whole81` warm forecaster (`~/snapshot/code`, `core81.py` / `train81.py` / `full89/forecast89.py`). It imports
none of GPT's code. Validation and benchmark numbers are in `validation/` and in the coordinator report.

## Files

| file | role |
|---|---|
| `wcommon.py` | model loading, LoRA (GPT-identical A init), chunked NLL, prompts, category gradients, preconditioner, hook-based scoring, state loading with a warm-set hash check |
| `warmup.py` | CLI: warm-up → `state.pt` (θ_w = A, B; Adam m, v; t; recipe; warm ids and their sha256; per-step stats) |
| `warm_score.py` | CLI: score a shard of corpus ids with a state; caches the directions next to the state (`dirs/`) under a file lock |
| `merge_warm.py` | CLI: merge shards; checks that every id is scored exactly once, all finite, and the same state and directions hashes are in every shard |
| `run_scoring.sh` | one shard per GPU, then merge |
| `run_jobs.py` | several warm-up + scoring jobs in one process (validation and recipe comparison only) |
| `validate_autograd.py` | validation 1: hook scores and directions vs plain autograd on an fp32 model |
| `compare_scores.py` | per-category Spearman and top-10% overlap, raw and after length-stratified z + category residual |
| `analyze_stage2.py` | recipe-variant comparison (stage 2) |

## Production usage

```bash
cd ~/clean/warm
# 1. Warm-up on one GPU: about 2 min for q35, 3.5 min for sm3 on the final 3.16M-token warm set. The selected
#    recipe (V1: rank 64, scale 0.25) is already built at stage2/{q35,sm3}_v1_s0.state.pt (A seed 23041,
#    data seed 8101). Its half-A directions are cached in stage2/dirs/. To rebuild:
CUDA_VISIBLE_DEVICES=0 ~/venv/bin/python warmup.py --model q35 --warm-ids warm_ids.npy --warm-hash 6b5e8ff6 \
    --rank 64 --scale 0.25 --out states/q35_v1.state.pt
# 2. Score with one shard per GPU, then merge. Warm-set posts are dropped from the ids automatically.
PROJ_DTYPE=bf16 ./run_scoring.sh q35 stage2/q35_v1_s0.state.pt A score_ids.npy runs/q35/v1_A 0,1,2,3,4,5,6,7 6b5e8ff6
#    → runs/q35/v1_A.npz: ids, scores [n,16] (names in items.json order), names, n_targets, state, directions
```

`PROJ_DTYPE=bf16` runs the projection GEMMs on bf16 operands with fp32 accumulation. Activations and output gradients
are already bf16, so only the saved directions and A, B get rounded. On 300 sample posts, bf16 vs fp32 gives per-category
Spearman ≥ 0.9999 for both models and both ranks. The differences (max 0.5% relative) equal the run-to-run
nondeterminism of the bf16 backward pass: two bf16 runs also differ by 0.4–0.5%. Speed gain: ×2.06 (q35) and ×2.16
(sm3) at rank 64, ×1.29 at rank 8. See `validation/proj_dtype_*.json`.

`--questions A` uses half-A questions for the directions (`qsplit.json` half == 0). `all` uses every question.
A comma list such as `A,B` scores several direction sets in one pass, with one output file per set.

## Recipe (defaults = GPT's)

- **Adapter.** Rank 8, scale 2 (y = Wx + 2·B(Ax)) on every `nn.Linear` in `model.model.layers`: 186 for q35 and 252
  for sm3. The names and order are identical to GPT's `warm.json` names. A is initialised exactly as in GPT's
  `Net`/`Adapter`: `torch.cuda.manual_seed_all(23041)`, then for each linear in `named_modules()` order,
  `torch.empty((8, d_in), cuda, fp32).uniform_(-1/√d_in, 1/√d_in)`. B = 0. The base model is frozen bf16. The LoRA
  masters are fp32. The LoRA forward uses bf16 copies with fp32 GEMM accumulation, as in GPT's `Adapter` and in
  `train_lora.py`.
- **Warm-up.** Explicit Adam as in `core81.Net.update`: β1 0.9, β2 0.95, ε 1e-8, bias-corrected, no weight decay.
  Constant lr 5e-5 for 64 steps. One pass over the warm posts: one seeded shuffle (data seed 8101) is cut into 64
  contiguous steps with about equal target counts. Step loss = summed token NLL / step targets, with fp32 logits.
  Micro-batches are right-padded and length-sorted (≤16,384 padded tokens), with flash SDPA and per-layer checkpointing.
- **Eligibility.** A post is used iff `len(ids)+1 ≤ 65,536` targets. This explains GPT's 1,279/1,280: `warm.json`
  row 149 has 73,056 q35, 71,268 sm3 and 65,568 lfm3 targets. GPT's rule (`buckets78.eligible`) takes the max over the
  q35, sm3 and lfm3 tokenizers. Ours uses the model's own tokenizer. Both drop the same post here. The production
  ids (`eligible_ids.npy` / `score_ids.npy`) are pre-filtered.
- **Preconditioner.** `pre = 1/(sqrt(v/(1-0.95^t)) + 1e-8)`, with t = 64 (the number of warm-up steps). GPT also
  multiplies by 2e-4, a positive scale with no effect on rankings.
- **Objective.** M_c(θ) is the mean, over the selected prompts of category c, of the softmax over the 4 letter logits
  (ids 32–35) at the flagged letter, at the last prompt position. Logits are fp32 from the bf16 final hidden state.
- **Direction.** `d_c = pre ⊙ ∇_θ M_c(θ_w)` over all LoRA params (A and B). The gradient is accumulated in fp32 by
  hooks: dM/dB = s·Σ δ (Ax)ᵀ and dM/dA = s·Σ (Bᵀδ) xᵀ.
- **Score.** `s_c(p) = -(1/T_p) · d_c · ∇_θ Σ_t ℓ_t(p; θ_w)`. For each linear, the hooks compute
  s·[(D_Bᵀδ_t)·(Ax_t) + (Bᵀδ_t)·(D_A x_t)] per token in fp32. Projection matrices are `[D_A^c…; A]` and `[D_B^c… | B]`,
  so each linear needs one GEMM forward and one backward. Results are summed per post with a padding mask. The hooks
  are recompute-safe: each linear attaches at most one hook per forward, and the number of hooks that fire is asserted.
  Batches are length-sorted and right-padded, with ≤32,768 padded tokens. Layers are checkpointed above 8,192 tokens.
- **Post tokenization.** `Tokenizer.from_file`, `encode_special_tokens=True`, `add_special_tokens=False`. Inputs are
  [bos]+v and targets v+[eos]. q35 uses bos = eos = 248044. sm3 uses bos 128000 and eos 128012. Target counts are
  asserted equal to GPT's `warm16_*` lengths.

## Deviations from GPT's code (all intentional; none changes the math)

1. **Warm-up step layout.** GPT used `pack_opt78.schedule(seed=8101, mix=1)`. That builds 64 steps of about equal
   targets, but each step holds one length class (posts bucketed by the 512/2k/8k/16k/32k/64k context caps), and
   the classes are interleaved in time. Ours uses one seeded shuffle cut into 64 mixed-length steps of about equal
   targets, the same rule as `train_lora.plan_steps` used by the fits. Effect: changing the data order only (seed
   8101 → 8102) moves scores far less than any real recipe change (see validation 3).
2. **Kernels and packing.** GPT ran its own packed varlen decoders: a custom gated-delta kernel and an **fp32 residual
   stream** for q35, and Triton RMSNorm/RoPE for sm3, with cu_seqlens packing. Ours uses the HF modules (fla kernels
   for q35's linear attention), a bf16 residual stream and right padding. This is the main source of the remaining
   ~1% rank disagreement.
3. **Precision of the projections.** GPT's direction gradients were bf16-rounded per batch, through autograd of
   `A.to(bf16)`. GPT's packed projection also used bf16 operands (`PackedTangent` casts the directions to the
   compute dtype). We accumulate dM/dθ and all score projections in fp32.
4. **Batch construction for prompts and posts.** GPT packed sequences into varlen batches. We use right-padded,
   length-sorted batches. The results are identical up to kernel numerics.
5. **Eligibility rule.** Ours uses the own-model tokenizer, GPT's the max over 3 tokenizers (see above). There is no
   difference on any set used here.
6. **Warm-up NLL.** fp32 logits in 4,096-token chunks (`train_lora.ChunkedNLL`). GPT used `loss78.token_nll` with its
   fused kernels.

## Validation (stage 1; files in `validation/`)

1. **Hooks vs autograd, fp32 model** (`validate_autograd.py`, 3 posts of 96–676 targets in one padded batch, random
   nonzero B, 2 random directions). sm3: max relative error 2.4e-5 vs per-post autograd, 2.5e-5 vs same-batch autograd.
   With checkpointing vs without: 1e-6. With categories split over passes vs not: 1.4e-6. Category gradients: 7e-6.
   q35: 3.6e-4 / 5.7e-4 vs same-batch autograd. That is the noise floor of q35's fp32 fla kernels: the same hook
   score with and without checkpointing differs by 3.2e-4, and per-post vs batched autograd differ by 5e-3.
   Category gradients: rel 1.5e-3, cosine 0.9999993.
2. **Reproduction of GPT's warm16 forecast** (GPT's warm.json, 1,279 posts; all-question directions; 2,048-post sample).
   Per-category Spearman, median [min, max], and top-10% overlap:
   q35 0.990 [0.99, 0.99], 0.929. sm3 0.982 [0.98, 0.99], 0.913. After length-stratified z and the category residual:
   q35 0.991, 0.912; sm3 0.983, 0.888. The warm-up target counts equal GPT's: 4,157,827 for q35, 4,023,556 for sm3.
3. **Data-order seed** (8101 vs 8102, same A init): q35 0.990 [0.98, 0.99], top-10% 0.933; sm3 0.988 [0.98, 0.99], 0.930.
   Note: changing the A-init seed as well moves scores much more (stage 2: q35 0.91).
4. **Half-A vs all-question directions** (same state): q35 0.989 [0.97, 1.00], top-10% 0.915; sm3 0.985 [0.90, 1.00],
   0.915. The lowest category is sm3 concealing-uncertainty at 0.90.

## Throughput (H200, bf16, sample of 2,048 posts with the corpus length mix, 16 directions)

| | warm-up | directions (16 cats, all questions) | scoring rank 8 | scoring rank 64 |
|---|---|---|---|---|
| q35 | 27k tok/s | 80 s | 18.8k tok/s | about 9k tok/s |
| sm3 | 16.8k tok/s | 155 s | 10.9k tok/s | 6.0k tok/s |

Projected wall time for the 42,158 score_ids posts (104.0M q35 / about 100M sm3 targets), rank 8, including model load
and directions: q35 about 14 min on 8 GPUs (about 15 min on 7); sm3 about 22 min on 8 GPUs (about 25 min on 7). Rank
64 roughly doubles scoring time. For rank ≥ 32 on posts near 60k tokens, the cached projections are bounded by
`--p-budget-gib` (default 40): such batches are scored in several category passes.

## Stage 2: recipe variants (half-A directions, final warm set, 1,970 sample posts; `validation/stage2_analysis.json`)

The seed index j changes both the A seed (23041+j) and the data order (8101+j). V0: GPT's recipe. V1: rank 64 with
scale 0.25 (scale·r = 16). V2: per-category z-mean of three V0 runs (seeds 0,2,4 vs 1,3,5). V3a: the first 16 of the
64 steps (same step size, about a quarter of the warm set). V3b: 256 steps, 4 passes with fresh shuffles; its first
64 steps equal V0. The table shows median per-category Spearman after length-stratified z + category residual.

| model | variant | seed stability | top-10% | split-half A/B | dev floor | vs GPT warm16 |
|---|---|---|---|---|---|---|
| q35 | V0 | 0.911 | 0.705 | 0.918 | 0.979 | 0.945 |
| q35 | **V1** | **0.979** | **0.857** | 0.919 | 0.979 | 0.924 |
| q35 | V2 | 0.964 | 0.826 | 0.917 | 0.979 | 0.933 |
| q35 | V3a | 0.911 | 0.714 | 0.934 | 0.958 | 0.845 |
| q35 | V3b | 0.938 | 0.774 | 0.922 | 1.000 | 0.776 |
| sm3 | V0 | 0.960 | 0.821 | 0.922 | 1.000 | 0.940 |
| sm3 | **V1** | **0.985** | **0.893** | 0.920 | 1.000 | 0.935 |
| sm3 | V2 | 0.986 | 0.897 | 0.921 | 1.000 | 0.937 |
| sm3 | V3a | 0.940 | 0.767 | 0.912 | 1.000 | 0.791 |
| sm3 | V3b | 0.961 | 0.819 | 0.928 | 1.000 | 0.787 |

Rank-8 noise comes mostly from the random A (the LoRA subspace). Changing only the data order gives 0.99 (stage 1).
Changing the A seed as well gives 0.91 for q35. Rank 64 removes most of that noise at the cost of one warm-up.

## Warm set

The production warm set is `warm_ids.npy` (1,280 posts, 3.16M q35 targets, ids sha256 `6b5e8ff6…`). Pass
`--warm-hash 6b5e8ff6` to every CLI. `load_state` asserts it before scoring, so a state built on another set cannot
be used by mistake. Warm-set posts are excluded from scoring unless `--keep-warm` is given.
