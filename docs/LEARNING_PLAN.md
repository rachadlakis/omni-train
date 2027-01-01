# Learning plan: first-tier machine learning engineer

26 weeks covering Linux, distributed training, post-training, and everything else a top ML engineering interview
tests. Distributed training and post-training are the two main subjects and get seven weeks each. OMNI-Train is the
practice lab, because it already contains working code for both.

**Pace:** 15 hours a week. With 10 hours a week it takes about 9 months. Keep the order either way.

| Phase | Weeks | Subject | You can show at the end |
|---|---|---|---|
| 1 | 1–4 | Linux, PyTorch, the transformer | A small GPT you wrote from an empty file |
| 2 | 5–11 | **Distributed training** | Your own DDP, and measured multi-GPU and multi-node runs |
| 3 | 12–18 | **Post-training** | SFT, DPO, PPO and GRPO models, evaluated honestly |
| 4 | 19–22 | Capstone: both together | One public project with a report |
| 5 | 23–26 | Interviews | Offers, or a precise list of what to fix |
| All | 1–26 | Coding practice, 3 hours a week | 120 or more solved problems |

## 1. What the job asks for

"ML engineer" covers three different jobs. Pick a main target by week 12, because they interview differently.

| Role | Daily work | Weight in this plan |
|---|---|---|
| **Training infrastructure / distributed training engineer** | Make big training runs fast, stable and cheap | Phase 2, then system design |
| **Post-training / RL engineer** | Turn a base model into a useful one: data, rewards, RL, evaluation | Phase 3, then experiments |
| **ML engineer at a large tech company** | Build and run ML products: ranking, recommendations, LLM features | Coding, ML system design, fundamentals |

What a small sample of postings from late 2026 asks for (a sample, not a survey):

| Skill | How often it matters | Where you learn it |
|---|---|---|
| Strong Python and PyTorch | Always | Weeks 3–4, then every week |
| FSDP, DeepSpeed / ZeRO, tensor and pipeline parallelism | Core for infrastructure roles, common for post-training | Weeks 5–8 |
| Multi-node debugging, NCCL, SLURM, Kubernetes, Ray | Core for infrastructure roles | Weeks 9–10, 18 |
| Profiling (PyTorch Profiler, Nsight) | Common | Week 11 |
| SFT, DPO, PPO, GRPO, reward models | Core for post-training roles | Weeks 12–16 |
| RL frameworks: verl, OpenRLHF | Often named in post-training roles | Week 18 |
| Evaluation, graders, synthetic data | Core for post-training roles | Weeks 12–13 |
| Inference: vLLM, KV cache, quantization | Common | Week 17 |
| CUDA / Triton kernels, FP8 | Usually a bonus | Optional, week 11 |
| Merged open-source contributions | A plus, and proof of everything above | Week 21 |

Sources: [OpenAI post-training](https://openai.com/careers/research-engineer-research-scientist-post-training-san-francisco/),
[NVIDIA RL frameworks](https://jobs.anitab.org/companies/nvidia/jobs/85212474-senior-software-engineer-rl-post-training-frameworks),
[IFM pre-training](https://jobs.lever.co/ifm-us/8ffd3dde-0f35-4246-9e20-e7c96023284d),
[Preference Model post-training](https://jobs.signalfire.com/companies/preference-model/jobs/83672710-member-of-technical-staff-research-post-training).

**An honest note:** many of these roles also ask for several years of experience, and a plan can't replace that. Public,
measured work is the best substitute, which is why each phase ends in something you can show.

## 2. Before week 1: where are you now?

Score each line 0 (no), 1 (with help), 2 (alone, without looking it up). Where you score 2, do only that week's
"Done when" check and move on. Repeat the test at weeks 11, 18 and 26.

| # | Can you... | Now | W11 | W18 | W26 |
|---|---|---|---|---|---|
| 1 | Run and recover a job on a remote Linux GPU machine? | | | | |
| 2 | Write multi-head attention with a causal mask from memory? | | | | |
| 3 | Estimate the GPU memory needed to train a 7B model? | | | | |
| 4 | Explain what DDP and FSDP send, and when? | | | | |
| 5 | Find out why a multi-GPU job hangs? | | | | |
| 6 | Derive the DPO loss and explain the role of `beta`? | | | | |
| 7 | Explain PPO vs GRPO, and choose between them? | | | | |
| 8 | Show that model B is really better than model A? | | | | |
| 9 | Solve a medium coding problem in 25 minutes? | | | | |
| 10 | Design a training platform on a whiteboard in 45 minutes? | | | | |

## 3. Every week

| Hours | What |
|---|---|
| 3 | Coding problems, three sessions of one hour. Follow the [NeetCode roadmap](https://neetcode.io/roadmap). Always timed. |
| 3 | Reading: one or two papers or chapters. Write five sentences on each from memory. |
| 7 | Building: the week's exercises |
| 2 | Writing `notes/week-NN.md`: what I predicted, what I measured, what broke and why |

**Two rules.** Predict a number before you measure it. And write the core of each method yourself *before* reading the
library or OMNI-Train version, then compare.

### Equipment

- **Laptop** (WSL2, RTX 4050 with 6 GB): Linux, multi-process runs on CPU, and LoRA post-training of a 0.5B model. Avoid
  long GPU benchmarks on it: they have restarted WSL before.
- **Rented machine with 2–4 GPUs of 24 GB or more:** weeks 9, 10, 18 and 20. Prepare every command on the laptop first,
  copy the results off, and delete the machine.

### Setup (once)

```bash
cd ~/projects/omni-train
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -m pytest
```

---

## Phase 1: foundations (weeks 1–4)

### Week 1: Linux, the shell and processes

- **Learn:** pipes, redirection, `grep`, `find`, `awk`; permissions; `PATH` and environment variables; `ps`, `htop`,
  signals, `lsof`, `ss`; Bash scripts with `set -euo pipefail`, quoting and `trap`.
- **Do:**
  - [ ] [OverTheWire Bandit](https://overthewire.org/wargames/bandit/), levels 0–15.
  - [ ] Write `gpu_log.sh`: log GPU use, memory and temperature to a CSV every N seconds, and stop cleanly on Ctrl-C.
  - [ ] Explain every line of [`scripts/launch.sh`](../scripts/launch.sh).
- **Read:** [The Missing Semester](https://missing.csail.mit.edu/), the shell lectures.

### Week 2: remote GPU machines

- **Learn:** SSH keys and `~/.ssh/config`, port forwarding, `rsync`, `tmux`; `df`, `du`, `free`, `/dev/shm`;
  `nvidia-smi`, `nvidia-smi topo -m`; Docker basics: image, container, volume, `--gpus all`.
- **Do:**
  - [ ] Make `ssh gpu` work. Start a job in `tmux`, disconnect, and come back to it. (No remote machine? Run an SSH
    server in WSL.)
  - [ ] Build a Docker image that runs the OMNI-Train unit tests.
  - [ ] Hold port 29500 with another program, start a `torchrun` job, read the error, find the program and stop it.

### Week 3: PyTorch and a GPT from scratch

- **Learn:** autograd, broadcasting, `view` vs `reshape`, cross-entropy, AdamW, learning-rate warmup, initialisation.
- **Do:**
  - [ ] Write backpropagation for a two-layer network in NumPy, and check it against PyTorch.
  - [ ] Write a GPT (attention, MLP, training loop, sampling) in one file and train it on a small text.
  - [ ] Check the first loss: an untrained model should score about `ln(vocab size)`, so about 10.8 for 50,257 tokens.
- **Read:** [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html),
  [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

### Week 4: a modern LLM

- **Learn:** RoPE, RMSNorm, SwiGLU, grouped-query attention, KV cache, mixed precision (why weights stay fp32 and compute
  runs in bf16), gradient checkpointing, scaling laws.
- **Do:**
  - [ ] Upgrade your GPT with those parts. Load Qwen2.5-0.5B weights into it and match the Hugging Face logits.
  - [ ] Add a KV cache and prove that the output doesn't change.
  - [ ] Plant five bugs (a wrong mask, a missing `zero_grad`, shifted labels...), and write down the symptom of each.
- **Read:** [CS336, Language Modeling from Scratch](https://cs336.stanford.edu/), as the main course for phases 1 and 2;
  [FlashAttention](https://arxiv.org/abs/2205.14135); [Chinchilla](https://arxiv.org/abs/2203.15556).

**Phase 1 done when:** you write causal multi-head attention from an empty file in 20 minutes, and you go from an SSH
address to a running job in 15.

---

## Phase 2: distributed training (weeks 5–11)

### Week 5: how GPUs talk to each other

- **Learn:** rank, world size, rendezvous, process groups; broadcast, all-reduce, all-gather, reduce-scatter; gloo and
  NCCL; NVLink, PCIe, InfiniBand.
- **Own this formula:** ring all-reduce of `S` bytes over `N` GPUs at `B` bytes/s takes about `2 · (N−1)/N · S/B`. The fp32
  gradients of a 494M-parameter model are about 2.0 GB, so 2 GPUs at 10 GB/s need about 0.2 s per step.
- **Do:**
  - [ ] Build a ring all-reduce from `send` and `recv` for 4 CPU processes.
  - [ ] Plot the time from 1 KB to 256 MB. Mark where latency ends and bandwidth begins.
  - [ ] Make one rank skip a collective. Diagnose the hang with `py-spy dump` (`pip install py-spy`) and
    `TORCH_DISTRIBUTED_DEBUG=DETAIL`.
- **Read:** [DEVICE_MESH_EXPLAINED.md](DEVICE_MESH_EXPLAINED.md).

### Week 6: data parallelism

- **Learn:** gradient buckets, overlap with the backward pass, `no_sync` and gradient accumulation, `DistributedSampler`.
- **Do:**
  - [ ] Write `mini_ddp.py` in under 100 lines, without `DistributedDataParallel`.
  - [ ] Prove it: 2 processes × batch 4 give the same gradient for **every parameter** as 1 process × batch 8. Compare
    gradients, not only losses: AdamW hides a wrong gradient scale.
  - [ ] Compare with [`data_parallel.py`](../omni_train/parallelism/data_parallel.py).
- **Read:** [PyTorch DDP](https://arxiv.org/abs/2006.15704).

### Week 7: ZeRO and FSDP

- **Learn:** what each ZeRO stage shards; when FSDP gathers weights and reduce-scatters gradients; meta-device init.
- **Own this estimate:** full fine-tuning with fp32 weights and AdamW needs 16 bytes per parameter (weights 4, gradients 4,
  moments 8) before activations. So 7B parameters need about 112 GB, and 70B about 1.1 TB.
- **Do:**
  - [ ] Compute per-GPU memory by hand for DDP and FSDP on 1, 2, 4 and 8 GPUs, then compare with the planner:

    ```bash
    python -m omni_train.planner --model Qwen/Qwen2.5-0.5B-Instruct --gpus 4 --gpu a100
    ```

  - [ ] Draw the startup of an FSDP run from [`fsdp.py`](../omni_train/strategies/fsdp.py).
- **Read:** [ZeRO](https://arxiv.org/abs/1910.02054), [PyTorch FSDP](https://arxiv.org/abs/2304.11277).

### Week 8: tensor, pipeline, context and expert parallelism

- **Learn:** what each one splits, what it sends, and which needs the fastest links.
- **Do:**
  - [ ] Write a column-parallel and a row-parallel linear layer. Check outputs and gradients against one process.
  - [ ] Run tensor × pipeline parallelism on the laptop with 4 CPU processes, then try three other layouts:

    ```bash
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 CONFIG_PATH=configs/custom_5d_cpu_demo.yaml bash scripts/launch.sh
    ```

  - [ ] Break one gradient rule on purpose, see which `python -m pytest -m dist` test catches it, then undo it.
- **Read:** [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook),
  [Megatron-LM](https://arxiv.org/abs/1909.08053), [5D_PARALLELISM.md](5D_PARALLELISM.md).

### Week 9: real GPUs (first rented session)

- **Do:**
  - [ ] First write down your predictions: bandwidth, step time and memory for solo, DDP and FSDP.
  - [ ] Follow [GPU_RUNBOOK.md](GPU_RUNBOOK.md). Allow 1.5 to 2.5 hours on 2 GPUs. These checks have never run on real
    multi-GPU hardware, so expect to find real bugs.
  - [ ] Make one table: predicted, planner, measured. Explain every large gap.

### Week 10: clusters

- **Learn:** SLURM (`sbatch`, `srun`, `squeue`, `scancel`, `sacct`; one task per node); Kubernetes pods, jobs, GPU requests;
  multi-node rendezvous.
- **Do:**
  - [ ] Run jobs on a small local cluster with
    [slurm-docker-cluster](https://github.com/giovtorres/slurm-docker-cluster).
  - [ ] **Real bug:** [`scripts/slurm_train.sh`](../scripts/slurm_train.sh) can't start training as written. Find out why,
    fix it and prove it.
  - [ ] Simulate two nodes on the laptop: two `torchrun` commands with `--nnodes=2 --rdzv_backend=c10d
    --rdzv_endpoint=localhost:29500 --rdzv_id=1`.
  - [ ] Rented session: 2 GPUs in one machine against 1 GPU in each of 2 machines. Explain the difference with the week 5
    formula.
- **Read:** [SLURM quick start](https://slurm.schedmd.com/quickstart.html),
  [Kubernetes basics](https://kubernetes.io/docs/tutorials/kubernetes-basics/).

<details><summary>Answer to the bug</summary>

It launches `-m omni_train.train --config ...`, but that module doesn't exist. The entry point is `train.py` at the
repository root, and it reads the `CONFIG_PATH` environment variable, not `--config`. It also sets
`CUDA_VISIBLE_DEVICES=0,...,7` although the job asks for 4 GPUs per node. `scripts/launch_slurm.py` gets the entry point and
the config right.

</details>

### Week 11: speed and surviving failures

- **Learn:** PyTorch Profiler; finding idle GPU time; data-loading stalls; checkpoint design; what happens when a node dies.
- **Do:**
  - [ ] Profile a training run, name its three largest costs, and make one thing at least 10% faster. Show it with repeats.
  - [ ] Make checkpoints crash-safe. Today OMNI-Train saves only once, after the last epoch; it writes straight into the final
    folder; and the LR schedule restarts on resume. Save every N steps, write to a temporary folder then rename it, and
    restore step, scheduler and data position.
  - [ ] Prove it: kill a run at step 10, resume it, and get the same final weights as an uninterrupted CPU run.
  - [ ] *Optional:* write one small CUDA or Triton kernel.
- **Read:** [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html).

**Phase 2 done when**, with no notes:

- [ ] You draw one DDP step and one FSDP step, and say what is sent and when.
- [ ] You choose a layout for 70B on 64 GPUs, and defend its memory and communication.
- [ ] You give your first three checks for "it hangs", "it runs out of memory" and "8 GPUs are only 3 times faster".

---

## Phase 3: post-training (weeks 12–18)

**Start applying in week 12**, two or three applications a month. Early interviews show you what to study.

### Week 12: supervised fine-tuning and data

- **Learn:** chat templates, loss masking, packing, LoRA and QLoRA, catastrophic forgetting; why data quality beats data
  quantity; synthetic data, deduplication, test-set contamination.
- **Do:**
  - [ ] Write LoRA as a wrapper around `nn.Linear`. Check that the merged and unmerged models give the same output.
  - [ ] Decode one training row and mark which tokens carry loss. Do this for every new dataset, always.
  - [ ] Train with [`llm_sft_lora_single_gpu.yaml`](../configs/llm_sft_lora_single_gpu.yaml).
  - [ ] Compare 1,000 carefully filtered rows with 10,000 raw ones.
- **Read:** [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314), and
  [the RLHF Book](https://rlhfbook.com/) as the main text for this phase.

### Week 13: evaluation

Before any more training. Without this, you can't tell whether later weeks worked.

- **Learn:** benchmarks and their limits, LLM judges and their biases (position, length), confidence intervals, paired tests.
- **Do:**
  - [ ] Evaluate the base and the SFT model with
    [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).
  - [ ] Build your own 100-question test set with an automatic grader. Measure how often the grader is wrong.
  - [ ] Give every result an interval. With 100 questions, an accuracy near 50% is uncertain by about ±10 points, so most
    small gains mean nothing.

### Week 14: preferences, reward models and DPO

- **Learn:** pairwise preferences, the Bradley-Terry model, reward models, over-optimisation; DPO, IPO, SimPO, ORPO.
- **Do:**
  - [ ] Derive the DPO loss on paper, then write it. At step 0 it must be exactly `ln 2 ≈ 0.693`.
  - [ ] Train with [`llm_dpo_lora_single_gpu.yaml`](../configs/llm_dpo_lora_single_gpu.yaml) at three values of `beta`.
  - [ ] Train a small reward model (OMNI-Train can use one but not train one, so this would be a useful contribution).
  - [ ] Check whether your DPO model improved, or only writes longer answers.
- **Read:** [InstructGPT](https://arxiv.org/abs/2203.02155), [DPO](https://arxiv.org/abs/2305.18290),
  [Reward model over-optimisation](https://arxiv.org/abs/2210.10760).

### Week 15: reinforcement learning and PPO

- **Learn:** policy gradient, baselines, advantages, GAE, importance ratios, clipping, the KL penalty.
- **Do:**
  - [ ] Write REINFORCE, then PPO, on CartPole. Make them learn before you touch an LLM.
  - [ ] Write GAE by hand for a 4-token answer, and check it against `gae` in
    [`losses.py`](../omni_train/post_training/losses.py).
  - [ ] Train with [`llm_ppo_lora_single_gpu.yaml`](../configs/llm_ppo_lora_single_gpu.yaml). Explain every metric it prints.
- **Read:** [Spinning Up in Deep RL](https://spinningup.openai.com/en/latest/), [PPO](https://arxiv.org/abs/1707.06347).

### Week 16: GRPO and reasoning

- **Learn:** group advantages, verifiable rewards, reward hacking, DAPO and Dr. GRPO changes.
- **Do:**
  - [ ] Write the GRPO loss yourself, then compare with `grpo_loss`. Explain why the loss stays near 0 while the reward climbs.
  - [ ] Train with [`llm_grpo_lora_single_gpu.yaml`](../configs/llm_grpo_lora_single_gpu.yaml). 6 GB is tight: lower
    `num_generations` if it runs out of memory.
  - [ ] Write a reward function with a loophole on purpose. Watch the model find it, then close it.
  - [ ] Compare SFT, DPO, PPO and GRPO on your week 13 test set, with intervals.
- **Read:** [DeepSeekMath](https://arxiv.org/abs/2402.03300), [DeepSeek-R1](https://arxiv.org/abs/2501.12948),
  [DAPO](https://arxiv.org/abs/2503.14476), [POST_TRAINING.md](POST_TRAINING.md).

### Week 17: inference

RL training spends much of its time generating text, so this belongs to both subjects.

- **Learn:** prefill and decode, continuous batching, paged KV cache, speculative decoding, quantization; latency against
  throughput.
- **Do:**
  - [ ] Compute the KV cache size by hand: `2 × layers × KV heads × head size × bytes`. For Qwen2.5-0.5B in 16-bit that is
    about 12 KB per token.
  - [ ] Serve your fine-tuned model with [vLLM](https://github.com/vllm-project/vllm). Plot throughput and latency against
    the number of simultaneous requests.
- **Read:** [PagedAttention](https://arxiv.org/abs/2309.06180), [Speculative decoding](https://arxiv.org/abs/2211.17192).

### Week 18: distributed post-training

Here the two main subjects meet, and this is where strong candidates stand out.

- **Learn:** why RL needs separate generation and training workers, how new weights reach the generators, Ray actors,
  synchronous vs asynchronous rollouts.
- **Do:**
  - [ ] Write a toy version in Ray: one trainer, two generators, weights sent after every update.
  - [ ] Read the main loop of [verl](https://github.com/volcengine/verl) or
    [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF). Draw who holds which weights, and when they move.
  - [ ] Rented session: GRPO on 2–4 GPUs with OMNI-Train, then the same task with verl. Where does each one spend its time?
- **Read:** [Ray Core](https://docs.ray.io/en/latest/ray-core/walkthrough.html).

**Phase 3 done when**, with no notes:

- [ ] You derive DPO, and explain the PPO and GRPO losses term by term.
- [ ] Given a product goal, you choose between prompting, SFT, DPO and RL, and say what data each one needs.
- [ ] You show that one of your models is better than another, with an interval, and say where it got worse.

---

## Phase 4: capstone (weeks 19–22)

One project that uses both subjects. Finish one rather than starting three.

| | Project | Best for |
|---|---|---|
| **A** (recommended) | **Make multi-GPU GRPO faster.** Add vLLM generation to OMNI-Train, measure the time per step before and after, and show that the model learns equally well. | Both infrastructure and post-training roles |
| B | **Can a simple model pick the fastest training strategy?** Test OMNI-Train's planner on real GPUs. Report how much slower its choice is than the true best. | Infrastructure roles |
| C | **What makes a small model reason better?** SFT, DPO and GRPO on the same compute budget, with careful evaluation. | Post-training roles |

**Why A:** generation inside the training step is a known bottleneck, OMNI-Train doesn't have this yet, the result is one
clear number, and it touches FSDP, RL and inference together.

- [ ] **Week 19:** a one-page protocol: question, expected number, what would prove you wrong. Then a pilot run.
- [ ] **Week 20:** the full runs, at least 3 repeats per case. Out of memory is also a result.
- [ ] **Week 21:** clean code, tests, one command that rebuilds every figure. Send one pull request to verl, OpenRLHF, TRL,
  vLLM or [TorchTitan](https://github.com/pytorch/torchtitan). A documentation or bug fix is a fine start.
- [ ] **Week 22:** a report of 5 to 8 pages with its limitations, and a short post that leads with the main figure. Follow
  [these benchmarking rules](https://htor.inf.ethz.ch/publications/index.php?pub=222). Get one expert review before
  publishing.

OMNI-Train is private at the moment. Decide in week 19 whether to open it or to publish the project separately: an employer
can't judge what they can't see.

---

## Phase 5: interviews (weeks 23–26)

### What to prepare

Formats differ between companies, so ask the recruiter for yours. Public candidate reports and guides describe these rounds
most often:

| Round | Practise until you can |
|---|---|
| **Coding** | Solve a medium problem in 25 minutes while talking: arrays, hashing, trees, graphs, heaps, binary search, dynamic programming |
| **ML coding** | Write from memory: attention, KV cache, RoPE, a training loop, LoRA, DPO loss, GAE, top-p sampling, k-means |
| **ML debugging** | Find the bugs in a broken training script. Reuse your five from week 4 |
| **ML fundamentals** | Explain bias and variance, regularisation, AdamW, normalisation, precision and recall, calibration, A/B tests |
| **Systems design** | Design a 70B training run on 64 GPUs; an RL training system; an LLM serving system |
| **ML system design** | Design a recommender, a search ranker, a support assistant: goal, data, model, evaluation, monitoring |
| **Your project** | Present it in 5 and in 30 minutes, with what failed and what you'd do next |
| **Behavioural** | Tell 6 true stories: a conflict, a failure, a hard bug, a disagreement, leading, learning fast |

For ML system design, use [Chip Huyen's notes](https://huyenchip.com/machine-learning-systems-design/toc.html). From week 12,
do one design question every two weeks.

### Week by week

- [ ] **Week 23:** CV and profile. Lead with results ("cut GRPO step time by X% on 4 GPUs") and link each to its code or
  report. List 30 positions in three groups: dream, good fit, practice.
- [ ] **Week 24:** 5 to 8 tailored applications. Message 2 people a week who do the work, with one specific question about it.
  Two mock interviews.
- [ ] **Weeks 25–26:** keep applying, with three mocks a week. After each real interview, write down every question you
  couldn't answer, and study those first.

**Phase 5 done when:** you pass mocks in all eight rounds, have 20 or more applications out, and score 2 on at least 8 of the
10 lines in section 2.

---

## If you fall behind

Keep these, in this order:

1. Coding practice, every week. Most loops have it, and it can't be crammed.
2. Weeks 3–4: the transformer from scratch.
3. Weeks 5–7 and 9: collectives, DDP, FSDP, real GPUs.
4. Weeks 12–14 and 16: SFT, evaluation, DPO, GRPO.
5. The capstone, made smaller but finished and public.

Shorten first: Kubernetes, context and expert parallelism, PPO training runs, the optional kernel.

## Progress

| Phase | Started | Finished | Best result (a number) | Hardest thing |
|---|---|---|---|---|
| 1. Foundations | | | | |
| 2. Distributed training | | | | |
| 3. Post-training | | | | |
| 4. Capstone | | | | |
| 5. Interviews | | | | |
