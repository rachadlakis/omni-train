# Project status and where to continue

Written 2026-12-17, when work paused. Everything is on GitHub on `main`, the only branch. There are no other branches, open work or stashes. The last code change is `96c61f8` (2026-12-13).

## 1. What is done

| Area | State | Where |
|---|---|---|
| Strategies: solo, DDP, FSDP2 (meta-device init, DCP and DTensor checkpoints) | done, unit + e2e tested on CPU | `omni_train/strategies/`, `omni_train/checkpoint.py` |
| LoRA / QLoRA (4-bit NF4, 8-bit) | done. QLoRA never on FSDP (enforced) | `omni_train/strategies/common.py` |
| `strategy: 5d`: DP + ZeRO-1, TP + SP, CP, PP (1F1B), EP for the custom MoE model | done. Gradient-exact `-m dist` tests on CPU. HF Llama, Mistral and Qwen2 only. | `omni_train/parallelism/`, `docs/5D_PARALLELISM.md` |
| Post-training: SFT, DPO / IPO / hinge, SimPO, ORPO, GRPO (grpo / dapo / dr_grpo), PPO (value head, reward models) | done on solo / DDP / FSDP. Not on 5d. | `omni_train/post_training/`, `docs/POST_TRAINING.md` |
| `strategy: auto` + capacity planner | done. The default strategy. Measures model, data and GPUs, and explains its choice in plain words. | `omni_train/advisor.py`, `omni_train/planner.py` |
| Planner fix for new or unknown models | done 2026-12-13. Reads config.json even when transformers doesn't know the model type. Raises `UnknownModelError` instead of guessing a size. Counts MoE shared experts and dense first layers, and uses the right expert width. | `dc48ae7` |
| HF export (merged LoRA; adapter-only for quantized runs) | done | `omni_train/export.py`, `scripts/merge_lora.py` |
| Web console + REST API (wizard, queue, capacity map, compare, logs, SLURM/remote launch) | done. Runs offline. | `ui/` |
| SLURM multi-node launch | done, not tried on a real cluster | `scripts/slurm_train.sh`, `scripts/launch_slurm.py` |
| Multi-GPU training | run by the author on 4 GPUs. The setup (GPU type, model, strategy) was not recorded, and the GPU runbook below has not been run. | `train.py` |
| GPU runbook: one script that checks everything CI can't | written, **never run** | `scripts/gpu_check.sh`, `scripts/gpu_bench.py`, `docs/GPU_RUNBOOK.md` |
| Study: fine-tuning, post-training and deploying Amazon Ergo (1.1T MoE) | written, with a roadmap | `docs/studies/ergo/` |

Tests: 635 unit tests, 16 e2e tests (the real `train.py` on CPU) and the `-m dist` suite, all green locally on 2026-12-13. CI (`.github/workflows/tests.yml`) runs them on GitHub. **The CI result for the last push (`96c61f8`) was not checked: look at the Actions tab first.**

## 2. What has never been verified

- **The multi-process test suite on real GPUs.** All DDP/FSDP/5d multi-process tests ran on CPU (gloo). FSDP's `-m dist` cases need at least 2 GPUs and have never run.
- **Planner timing on any GPU other than an RTX 4050.** On that GPU, measured step times were about 1.7× slower than the planner's estimate (SFT LoRA, Qwen 0.5B: 0.262 s/step measured, 0.152 s/step estimated). Memory figures are calibrated on measured peaks.
- **SLURM on a real controller.**

## 3. Where to continue (in order)

1. **Check CI** on `main` (Actions tab). Fix anything red.
2. **Run the GPU runbook** on a rented 2–4 GPU machine: `bash scripts/gpu_check.sh --setup`, following `docs/GPU_RUNBOOK.md`. Then:
   - fix every FAIL;
   - recalibrate the planner from `bench/bench.md`: the `MEASURED` list in `tests/test_planner.py`, the MFU table, and the FSDP/DDP memory terms;
   - remove any "measured on one GPU only" caveats that no longer apply.
3. **Ergo roadmap, §6.2 of `docs/studies/ergo/README.md`.** Step 1 (planner) is done. Next:
   - **"Ergo-mini" in `omni_train/parallelism/model.py`:** ReLU² experts, a shared expert, sigmoid top-k routing, aux-loss-free balancing bias, expert-output RMSNorm, pre/post norms with residual scales, sliding-window plus global layers, Q/K norm. Test it on CPU with the existing gradient-equivalence `-m dist` tests.
   - **HF Ergo loader for 5d** (`parallelism/hf.py`).
   - **LoRA under 5d.**
   - **Rollouts from SGLang/vLLM** for GRPO/PPO.
4. **Post-training, still missing:** KTO, reward-model training, sequence packing, post-training under 5d, a separate critic model, GRPO `num_iterations > 1`.
5. **5d, still missing:** PEFT/quantization, web UI support (5d templates are hidden in `ui/static/app.js`), vocab-parallel cross-entropy, zig-zag ring attention, interleaved PP, MoE HF checkpoints.
6. **Release:** final review, then switch the repo from private to public. License: PolyForm Noncommercial 1.0.0, chosen on purpose.

## 4. Known small issues

- `docs/archived/OMNI-Train Field Guide.html` uses the paths from before the `omni_train/` package move (stale, archived).
- `ui/app.py` and `ui/queue.py` use CRLF line endings. Keep them when editing.

## 5. Picking it up again

```bash
git clone git@github.com:rachadlakis/omni-train.git && cd omni-train
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
cp .env.example .env            # add HF_TOKEN (gated models), optionally WANDB_API_KEY
HF_HUB_OFFLINE=1 python -m pytest           # unit, ~1 min
HF_HUB_OFFLINE=1 python -m pytest -m e2e    # ~2 min
python -m pytest -m dist                    # ~5 min, CPU
```

`CLAUDE.md` is the architecture reference: every rule the code relies on is written there.

Lessons worth keeping:
- Any change to gradient sync or a new loss must keep the per-parameter gradient comparison in `-m dist` green. Loss-only checks missed a real bug once.
- Never state an accuracy figure that was not measured.
- On a small machine (7 GB RAM), don't run two GPU training jobs at once. WSL rebooted.
- The product repo (Perceptron Solutions, "Morpheus") holds only a blueprint. The code moves there once, when done, following its `BLUEPRINT.md`. Don't sync code there before that.

## 6. Not in the repo (lost when the local folder is deleted)

- `ui/queue.db`: local job-queue history (32 KB), and `ui/_active_config.yaml`. Neither is needed.
- `.venv/` and caches: rebuilt by the setup above.
- No `.env` exists, and `checkpoints/` and `logs/` are empty.
