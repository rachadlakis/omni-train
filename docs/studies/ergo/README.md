# Study: fine-tuning, post-training and deploying Amazon Ergo (1.1T-A55B)

Status: **study, started 2026-12-13.** Nothing here has run on Ergo yet. The facts in §1 come from the model's own `config.json`, weight index, chat template and license on the Hub. The memory figures come from [`ergo_memory.py`](ergo_memory.py), which derives them from that config and checks itself against the Hub's parameter count (0.01 % off). Claims taken from press or third-party pages are marked *(secondary)*.

## TL;DR

- **Ergo is a 1.1T-parameter mixture-of-experts model with about 55B parameters active per token.** It has 64 layers. Each MoE layer holds 256 routed experts, sends each token to 8 of them, and adds one shared expert. 98 % of the weights (1,082B) are routed experts. Only 23B parameters are "dense" (attention, shared experts, embeddings).
- **Fine-tuning means LoRA with expert parallelism (EP).** Full fine-tuning needs 17.7 TB of training state, at least 128 B200 or 256 H100 before any activations. LoRA on the frozen MXFP8 base fits on 8 B200 (1 node). On the BF16 base it needs 16 B200 (2 nodes).
- **FSDP without EP cannot train this model**, whatever the GPU count. FSDP gathers a whole layer onto every GPU before using it. One Ergo MoE layer is 17.5B parameters: 70 GB in fp32, 140 GB with prefetch. Experts must be partitioned across GPUs (EP), not gathered.
- **Post-training (SFT, DPO, GRPO) works with today's algorithms, with three Ergo-specific traps:**
  - Every assistant turn has a reasoning block. SFT data without reasoning teaches the model to skip it.
  - The router must be frozen or carefully managed.
  - RL rollouts must come from SGLang or vLLM, with routing replay to keep the rollout and training policies the same.
- **Deployment:** Bedrock costs $1 per million input tokens and $3 per million output, with zero data retention. Self-hosting the MXFP4 checkpoint (626 GB) takes one 8×B200 or 8×H200 node with SGLang or vLLM, both supported since launch. The license requires a separate agreement with Amazon only for a model-as-a-service business with more than $20M a year in revenue.
- **omni-train today cannot train Ergo.** Its planner used to say Ergo "fits on one GPU". That is fixed (§6.1). The roadmap in §6 builds the missing pieces in an order that can be tested on a laptop first.

---

## 1. What Ergo is (verified)

| | Value | Source |
|---|---|---|
| Developer, release | Amazon Frontier Model Research, 2026-12-01 | model card |
| Hub repos | `Amazon-FMR/Ergo` (MXFP4, 626 GB), `Ergo-mxfp8` (1.17 TB), `Ergo-bf16` (2.22 TB), `Ergo-dspark` (not described) | model card, Hub API |
| HF class | `ErgoForCausalLM`, `model_type: ergo`. Transformers inference and fine-tuning should use the BF16 repo. | config.json, card |
| Parameters | 1,105.55B total (Hub). 54.8B active per token (computed; the card says 55B) | Hub API, `ergo_memory.py` |
| Layers | 64. Block 0 is a dense FFN (32,768 wide). Blocks 1–63 are MoE. | config |
| Hidden size, vocab | 8,192 and 262,144. Embeddings are untied. | config |
| Attention | GQA with 64 query heads, 8 KV heads and head_dim 128, fused `wqkv`, Q/K RMSNorm. One block in four is global (16 layers). The other 48 use a 512-token sliding window. RoPE θ = 1e6. The global layers use NoPE *(secondary: Raschka gallery)*. | config, weight names |
| MoE | 256 routed experts of width 4,096, 8 per token, plus one shared expert of width 8,192. Sigmoid top-k routing with scale √8 = 2.83. DeepSeek-style aux-loss-free balancing (`router_bias`). An RMSNorm on each expert's output. ReLU² experts (up/down only, no gate). | config, weight names |
| Norms | Pre-norm and post-norm around attention and the FFN, plus learned residual scales (`post_*_residual.scale`). `rms_norm_eps` = 1e-12. | weight names |
| Context | 1,048,576 tokens. Up to 128K output. | config, card |
| Chat format | `Label<ctrl0>…<ctrl100>` turns. The assistant turn is `<ctrl1>reasoning<ctrl2>answer`. Tool calls are `<ctrl3>{json}<ctrl4>`. Tool results come back as the `CodeExecutor` role, matched to calls by order, with no call ids. `enable_thinking=False` emits an empty reasoning block. | chat_template.jinja |
| Sampling | temperature 1.0, top_p 0.99 | generation_config, card |
| Limits | Text only. "Always reasons." Focused on coding and agentic work. Knowledge cutoff June 2026. | card |
| License | Amazon Ergo Open-Weights License: use, modify, fine-tune, redistribute and sell, all allowed. See §5.4. | LICENSE.md |

Benchmarks are Amazon's own runs (DeepSWE 74.2, Terminal-Bench 4.0 46.2, FrontierSWE v2 31.5). Kimi K3.1 Pro leads on 8 of the 12 rows Amazon reports. Treat the figures as vendor claims until they are reproduced.

## 2. The memory arithmetic

All figures below come from `python docs/studies/ergo/ergo_memory.py`, with 90 % of GPU memory usable. GPU counts are rounded up to a power of two.

| What has to sit in GPU memory | Size | H100 80G | H200 141G | B200 192G | B300/MI355X 288G |
|---|---|---|---|---|---|
| Full FT, 16 B/param (omni-train's fp32 rule, or bf16 + fp32 master) | 17.7 TB | 256 | 256 | 128 | 128 |
| Full FT, 8 B/param (bf16 weights, grads and AdamW moments) | 8.8 TB | 128 | 128 | 64 | 64 |
| LoRA, frozen BF16 base | 2.21 TB | 32 | 32 | 16 | 16 |
| LoRA, frozen MXFP8 base | 1.16 TB | 32 | 16 | 8 | 8 |
| LoRA, frozen MXFP4 base | 0.62 TB | 16 | 8 | 4 | 4 |
| Serve MXFP4 (weights only, no KV cache) | 0.62 TB | 16 | 8 | 4 | 4 |

These counts hold the state only. Activations, logits and the KV cache need more room, so round up one step in practice. The rest of the arithmetic:

- **One expert is 67M parameters. One MoE layer is 17.5B.** Under EP=16, each GPU holds 16 experts per layer: 135 GB in BF16 or 36 GB in MXFP4 across all 63 layers. EP=32 halves that.
- **Logits.** At 262k vocab, a 4k-token sequence makes 4.3 GB of fp32 logits, plus the same again for their gradient. A 32k-token sequence makes 34 GB. Chunked or vocab-parallel cross-entropy is required, not optional.
- **KV cache.** Only the 16 global layers grow with length, at 64 KiB per token in BF16. The sliding-window layers are capped at 512 tokens. One sequence needs 8 GiB at 128k tokens and 64 GiB at 1M (half that with an FP8 KV cache). That is a quarter of what a naive 64-layer figure suggests (the 256 KiB/token in some write-ups).
- **LoRA size (r = 16).** Attention only: 36M parameters. Attention plus the shared experts: 69M. Every routed expert as well: 6.4B. LoRA on routed experts is "LoRA" in name only: it costs about as much optimizer state as a 6B full fine-tune.
- **Compute is not the bottleneck; memory is.** Each token costs about 6 × 54.8B FLOPs in full FT, and about 4× instead of 6× in LoRA, which skips weight gradients. One billion SFT tokens is ≈ 3.3e20 FLOPs: about 200 B200-hours at 20 % MFU (MoE rarely does better). That is under 2 hours on the 128 GPUs that full FT needs for memory anyway.

## 3. Fine-tuning study

### 3.1 Options, in order of recommendation

| | A. LoRA on MXFP8 base | B. LoRA on BF16 base | C. Full fine-tune |
|---|---|---|---|
| Minimum hardware | 1 × 8 B200 (or 2 × 8 H200) | 2 × 8 B200 | 16–32 × 8 B200 |
| Base weights | `Ergo-mxfp8`, dequantised per expert-GEMM | `Ergo-bf16` | `Ergo-bf16` |
| Parallelism | EP=8 for experts. TP=8 or FSDP for the dense 23B. | EP=16 for experts. FSDP/TP for the dense part. | EP × FSDP/ZeRO-1 × PP, plus CP for long sequences |
| Trainable | attention + shared experts (69M), optionally routed experts | same | everything |
| Risk | MX dequant kernel with a backward pass (grad wrt input only) must exist for Ergo's expert layout | lowest software risk | cost, router drift, catastrophic forgetting |
| When | first experiment, most domain/style adaptation | if A's kernels are missing or A loses quality | only with > 1B tokens of new-domain data |

The MXFP4 base (4 B200) is tempting. Training through 4-bit expert weights, however, is QLoRA-on-MXFP4: gpt-oss showed it works, but it needs a dedicated kernel, and the quality loss is unmeasured for Ergo. **Experiment E2 (§7) measures A against B before committing.**

### 3.2 MoE-specific decisions (these differ from dense-model fine-tuning)

1. **Freeze the router (`gate_kernel`) and the balancing bias (`router_bias`).** Narrow fine-tuning data (one codebase, one language) concentrates tokens on a few experts. A router that is allowed to learn collapses onto them, and the aux-loss-free bias update would chase that. Log the per-expert token load at every step anyway. If the max/mean load rises above about 4×, stop.
2. **Where to put LoRA.** Start with attention plus the shared expert, which every token passes through. Add routed-expert LoRA only if E3 shows the shared-only version plateaus. Routed-expert LoRA multiplies the trainable size by about 90 and needs grouped-GEMM LoRA kernels.
3. **Expert-output RMSNorm and the √8 routing scale** sit inside the MoE block. A LoRA on `up_proj`/`down_proj` passes through that norm. Its effective learning rate therefore differs from attention's: use separate LR groups.
4. **ReLU² activations** produce larger activation outliers than SwiGLU. Keep LoRA in fp32 (omni-train's rule already does), and keep the frozen expert GEMMs in at least bf16 accumulate.
5. **Sliding-window plus global attention:** packing many short samples into a 32k sequence is safe for the local layers (512-token window). The global layers need document masking, or they attend across sample boundaries.
6. **Long context.** Up to about 32k tokens per sample fits with activation checkpointing. For 128k+ agent trajectories, add context parallelism over the 16 global layers only; the local layers need just a 512-token halo exchange.
7. **Evaluation.** Ergo is sold on agentic coding. Fine-tuning regresses on that first. Gate every checkpoint on a fixed slice of DeepSWE/Terminal-Bench-style tasks plus the target task, not on loss.

### 3.3 Software candidates (Ergo support unverified unless stated)

- **Verified:** SGLang and vLLM for inference (day one, per the card); Transformers via `Ergo-bf16` (per the card; transformers 5.8.1 in this venv does not know `model_type: ergo`); "ready-to-run SageMaker recipes" for post-training *(secondary: AWS Builder article)*.
- **To check:** SageMaker HyperPod recipes (likely the fastest path on AWS), Megatron-Core/Megatron-Bridge (most mature EP + grouped GEMM), torchtitan (EP in plain PyTorch), DeepSpeed-MoE, and Unsloth (MXFP4 LoRA for gpt-oss).

## 4. Post-training study

The algorithms in omni-train (`omni_train/post_training/`) carry over unchanged. Two things change: the infrastructure underneath, and the data rules.

### 4.1 SFT

- **The reasoning block is mandatory.** The template writes `<ctrl1>{reasoning_content}<ctrl2>` into every assistant turn, empty when the field is missing. SFT on plain `messages` without `reasoning_content` teaches the model to answer with no reasoning. The card says the model "always reasons", so this is a behaviour change, not a style tweak. Options:
  - generate reasoning for the targets with Ergo itself (rejection sampling: keep only correct ones; the recommended option);
  - mask the reasoning span out of the loss and train on the answer only;
  - train with `enable_thinking=False` on purpose and accept the mode.
- **Prompt and answer split.** omni-train's rule is that the prompt rendered with `add_generation_prompt=True` must be a string prefix of the full conversation. That holds for Ergo: the generation prompt ends in `Assistant<ctrl0><ctrl1>`. The answer span starts with the reasoning text.
- **Tool use.** Tool results match calls by order (no call ids). Multi-call training data must keep calls and results in the same order, or the template reorders them silently.
- **EOS is `<ctrl100>`.** `add_bos_token` and `add_eos_token` are both false. omni-train's "BOS + prompt + answer + EOS" fallback applies only without a template, and must not be used here.

### 4.2 DPO / SimPO / ORPO

- omni-train's design (chosen and rejected in one `[2B, T]` forward, reference log-probs precomputed once from the step-0 policy) suits Ergo well. Precomputing reference log-probs for a 1.1T model takes one forward pass over the dataset with no second model in memory.
- Preference pairs should differ in the **answer and the reasoning**. If both share a generated reasoning prefix, the loss falls almost entirely on the answer tokens, which is usually what is wanted.
- Long reasoning traces make sequences long. Budget for 16–32k tokens per pair, i.e. 2 × that per row.

### 4.3 GRPO / PPO (agentic RL for coding)

This is where Ergo's scale changes the design the most:

1. **Rollouts cannot use HF `generate`.** omni-train's GRPO samples with `model.generate` inside the step. At 1.1T parameters with 16–128k-token reasoning completions, generation needs a serving engine: SGLang or vLLM with EP, as in §5. The trainer and the engine then run as separate GPU pools (or time-share), as in verl/slime/OpenRLHF.
2. **Weight sync.** After each update, the new policy must reach the engine. With LoRA, only the adapter moves (69M params, under 300 MB in fp32). With full FT, 2.2 TB moves per step, which rules full-FT RL out for a first study.
3. **Train-inference mismatch.** The engine serves MXFP4/MXFP8 with FP8 KV and its own kernels; the trainer runs BF16. Log-probs differ, and for MoE **the router can pick different experts** in the two. Use routing replay (record the engine's expert choices and force them in the training forward) plus truncated importance sampling on the log-prob ratio.
4. **Reward.** Ergo's strength is code. Rewards should be executed tests in sandboxes. omni-train's `module:function` rewards already allow this, but at RL batch sizes the sandbox fleet becomes its own service.
5. **KL reference = adapters disabled.** omni-train already does this for LoRA, and it fits Ergo: no second 1.1T model.
6. **Completion length.** Up to 128k output tokens per sample. Start with a capped budget (8–16k) and curriculum upward. DAPO-style token-level loss (`loss_type: dapo`, already implemented) avoids the length bias of per-sequence means.

## 5. Deployment study

### 5.1 Choose: Bedrock or self-host

| | Bedrock | Self-host |
|---|---|---|
| Price | $1 / M input, $0.03 / M cached input, $3 / M output | hardware (one 8×B200 node for MXFP4) + operations |
| Speed | 400+ output tok/s. Turbo (preview) 2,200. | Vultr measured 47k total tok/s at 512 concurrent requests on B200 + SGLang *(secondary)* |
| Data | zero retention, Nitro, no operator access | yours to protect |
| Fine-tuned weights | Bedrock fine-tuning or import for Ergo: not announced | anything |
| Break-even | Roughly: one node at an assumed ~$40–60/h break-evens around 15–20M output tokens per hour of sustained use. Below that, Bedrock is cheaper. | |

The break-even row is an estimate to replace with real quotes.

### 5.2 Self-hosting recipes

From the vendor cookbooks ([SGLang](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo), [vLLM](https://recipes.vllm.ai/Amazon-FMR/Ergo)) and Vultr's tested configurations *(secondary)*:

```bash
# SGLang, 8×B200, MXFP4
python -m sglang.launch_server --model-path Amazon-FMR/Ergo --trust-remote-code \
  --tp 8 --ep 8 --mem-fraction-static 0.8 --max-running-requests 1024 \
  --moe-a2a-backend megamoe --enable-shared-experts-attn-tp --enable-fp32-lm-head \
  --tool-call-parser ergo --reasoning-parser ergo

# vLLM, 8×MI355X (ROCm image vllm/vllm-openai-rocm:amazon-fmr-ergo)
vllm serve Amazon-FMR/Ergo --trust-remote-code --tensor-parallel-size 8 --enable-expert-parallel \
  --kv-cache-dtype fp8 --max-num-seqs 1024 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo
```

Sizing rules from §2:
- **MXFP4 on 8×B200:** 626 GB of weights out of about 1.38 TB usable leaves about 750 GB for KV. With an FP8 KV cache (32 KiB/token), that is about 23M cached tokens: roughly 180 concurrent 128k-token agent sessions.
- **8×H200** also fits MXFP4, with about 390 GB left for KV.
- **8×H100** does not fit, even weights-only (626 GB on 640 GB). It needs 2 nodes.
- **MXFP8** needs 8×B200 (about 210 GB left for KV) or 16×H200.
- Use `--enable-fp32-lm-head`: the 262k-way softmax in low precision is a known source of sampling drift.

### 5.3 Serving a fine-tuned Ergo

- **LoRA on attention and the shared expert** can usually be served as a hot-swappable adapter. Check SGLang and vLLM adapter support for `ErgoForCausalLM` before relying on it (unverified).
- **Merge and requantize:** merge the LoRA into the BF16 weights, then requantize the experts to MXFP4/MXFP8. Measure the requantization error on the same eval gate as §3.2.7. A LoRA confined to non-expert layers leaves the expert tensors untouched, so the shipped MXFP4 expert weights can be reused byte for byte. That is a strong practical argument for option A's default LoRA targets.
- omni-train's `export_hf` writes HF safetensors. For Ergo it would also need to keep the original tensor names (`attention.wqkv`, `feed_forward.up_proj` + `*_scale`), or the serving engines will not load it.

### 5.4 License points that matter for deployment

- You may use, fine-tune, redistribute and sell it, and must include the license with every copy.
- **Clause 3:** a "Model as a Service business" (third parties send inputs or training data and get outputs via API) with group revenue above **$20M in any 12 months** needs a separate written agreement with Amazon. Internal use, and Ergo powering features of your own product, are exempt.
- No attempts to reconstruct the training data (clause 4).
- The acceptable use policy applies to fine-tuned versions too, including "intentionally circumvent safety measures".
- Not for users under 18. Not validated for EU AI Act high-risk uses. Consequential decisions need human oversight.

## 6. What omni-train needs (gap analysis + roadmap)

### 6.1 Today

| Need | omni-train now |
|---|---|
| Load `ErgoForCausalLM` | No. `AutoConfig` in this venv (transformers 5.8.1) fails on `model_type: ergo`. |
| Expert parallelism | Only under `strategy: 5d` with `custom_transformer`. "MoE HF checkpoints" are listed as not supported. |
| LoRA with 5d | Not supported (`_parse_5d` refuses PEFT). |
| FSDP + LoRA | Keeps fp32 throughout (4.4 TB of weights) and gathers whole layers. Cannot fit. |
| Rollouts from a serving engine | No. GRPO/PPO sample with `generate`. |
| Planner | **Fixed 2026-12-13** (roadmap step 1). Before: `python -m omni_train.planner --model Amazon-FMR/Ergo-bf16` reported *"Fits on one GPU. ~4.2 GB"*. `advisor.hf_config` swallows the `AutoConfig` failure, and `resolve_spec` falls back to a **350M-parameter** guess because the name carries no size. Given the real config (scratch script), it correctly says `infeasible` for every solo/DDP/FSDP option. Now it reads Ergo (preset, or the raw config.json when transformers doesn't know `ergo`), says `infeasible` on one node, and explains that FSDP gathers all 256 experts. An unreadable model with no size in its name is an error, not a guess. |

### 6.2 Roadmap, cheapest first

1. **Fix the planner. Done 2026-12-13.**
   - When `AutoConfig` fails, read the raw `config.json` with `hf_hub_download`; `spec_from_hf_config` only needs a dict.
   - When nothing can be read, report "unknown size" instead of planning a 350M guess.
   - Add `shared_intermediate_size`, `first_dense_intermediate_size`, `num_dense_blocks` and `moe_intermediate_size`-vs-`intermediate_size` to `ModelSpec`.
   - Add an Ergo preset so it works offline.
   - Test: the Ergo config gives 1,105B ± 0.5 % and is never "single_gpu".
2. **"Ergo-mini" in `parallelism/model.py` (laptop-testable).** Add the architecture features to the 5d model: ReLU² experts, a shared expert, sigmoid top-k with a routed scale, the aux-loss-free bias, expert-output RMSNorm, pre/post norms with residual scales, sliding-window plus global (NoPE) layers, and Q/K norm. A config of about 2 layers × 16 experts runs under the existing `-m dist` gradient-equivalence tests on CPU. This is where the EP and gradient rules from CLAUDE.md (expert grads ÷ dp×cp) get re-checked for the shared expert.
3. **HF Ergo loader for 5d** (`parallelism/hf.py`). Read the safetensors slice by slice per (pp, tp, ep) rank, as for Llama. That includes dequantizing MXFP8/MXFP4 experts on load, or reading `Ergo-bf16`. Check logit parity against a truncated Ergo (first 2 layers, 16 experts sliced out) on CPU.
4. **LoRA under 5d.** Adapters on attention and the shared expert only, with the router frozen. This is the minimum for option A/B.
5. **Engine rollouts for GRPO/PPO.** A `Rollout` producer backed by an SGLang server. The `Rollout` dataclass already separates sampling from scoring. Adapter weight sync, routing replay.
6. **Rented-GPU validation** (`scripts/gpu_check.sh` style) on one 8×B200 node: E1–E3 below.

Steps 1–3 need no GPU. Step 2 is also the natural public showcase for `strategy: 5d`: a frontier architecture reproduced at small scale with gradient-exact tests.

## 7. Experiments to run

| # | Question | Setup | Cost |
|---|---|---|---|
| E0 | Does serving match the card? | SGLang MXFP4 on 8×B200: throughput, fp8-KV quality on a 200-task coding slice | ~4 node-hours |
| E1 | Does LoRA training fit as computed? | LoRA (attention + shared) on `Ergo-mxfp8`, EP=8, 8k sequences: peak memory against §2 | ~2 node-hours |
| E2 | Is the MXFP8 or MXFP4 base good enough to train through? | same SFT data on BF16 (2 nodes) vs MXFP8 vs MXFP4 base: eval delta | ~3 × 6 node-hours |
| E3 | Is shared-only LoRA enough? | +routed-expert LoRA vs shared-only, same tokens: target-task gain against agentic-coding regression | ~2 × 6 node-hours |
| E4 | Router: frozen vs trainable | expert-load histogram + eval | ~6 node-hours |
| E5 | GRPO with engine rollouts and routing replay | 1 node of engine + 1 of trainer, sandboxed unit-test reward, 8k completion cap | ~2 × 24 node-hours |

## 8. Open questions

- Are the global layers NoPE (Raschka) or RoPE θ = 1e6 (config field present)? The answer matters for context extension beyond 1M and for CP.
- Where exactly do the post-norms and the `*_residual.scale` tensors sit in the residual path? The modeling code is in Transformers, not in the repo. Read it when a Transformers release with Ergo is installed.
- What is `Ergo-dspark`? A speculative-decoding draft model would matter for §5.
- Which Transformers version adds `ErgoForCausalLM`, and does it ship grouped-GEMM experts or a Python loop over 256 experts? (The loop would be too slow to train.)
- Will Bedrock offer fine-tuning or custom import for Ergo? That would change the self-host calculus in §5.1.

## Sources

- Model card, config, weight index, chat template, license: <https://huggingface.co/Amazon-FMR/Ergo> and `Amazon-FMR/Ergo-bf16` (Hub API)
- Architecture notes: <https://sebastianraschka.com/llm-architecture-gallery/models/amazon-ergo-1-1t-a55b/>
- Serving configurations and GGUF build: <https://docs.vultr.com/models/amazon-ergo/ergo>
- AWS Builder article (precisions, SageMaker recipes, pricing): <https://builder.aws.com/content/3MxHshvoAQ0GLoOC6yGeVG5dSSA/meet-amazon-ergo-awss-new-t-open-weight-ai-model-built-for-coding-fast-agents>
- Coverage: [InfoQ](https://infoq.com/news/2026/12/amazon-ergo), [The New Stack](https://thenewstack.io/aws-ergo-model), [VentureBeat](https://venturebeat.com/technology/amazon-debuts-open-weights-ai-model-ergo-running-at-up-to-2-200-tokens-per-second-on-its-trainium-chips), [Interesting Engineering](https://interestingengineering.com/ai-robotics/amazon-ergo-1-1-trillion-parameter-open-model)
