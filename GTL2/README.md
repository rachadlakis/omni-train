# GTL2: GTL for LLMs with FSDP2

A small, clean project to test Guided Transfer Learning (GTL, Nikolić et al. 2023, arXiv 2303.16154) on
causal language models, on one GPU or many (FSDP2). Full fine-tuning only: no LoRA, no quantization.

It fixes the problems found in the earlier GTL experiments:

| Problem in the old code                              | How it is handled here                                                     |
| ---------------------------------------------------- | -------------------------------------------------------------------------- |
| Weights in bfloat16 (small updates rounded away)     | Weights always float32; FSDP2 mixed precision does the maths in bfloat16   |
| Padding counted in the loss                          | Padding labels are -100 (masked by attention, since pad = eos)             |
| Adam cancels the guidance (guidance on the gradient) | Guidance on the weight change after AdamW: `new = old + G * (new - old)` |
| Weight decay moves "frozen" weights                  | Same fix: guidance 0 means no change at all                                |
| Unequal scouts                                       | Every scout runs the same `max_steps` with the same batch size           |
| Validation shuffled / padding in validation          | Fixed validation order, token-weighted loss, padding and filler excluded   |
| One seed, no fair baseline                           | 3 seeds, early stopping, random-mask baseline, automatic summary           |

## Results so far (laptop GPU, SmolLM2-135M)

Target: DeepMind Mathematics ([suolyer/pile_dm-mathematics](https://huggingface.co/datasets/suolyer/pile_dm-mathematics)), full fine-tuning on 5, 50 or 200 texts. Two guidance matrices built the same way (6 scouts x 500 steps x ~1,000 texts): **general** from six non-maths Pile topics (Wikipedia, GitHub, arXiv, PubMed, Stack Exchange, FreeLaw) and **maths** from the DeepMind Mathematics test split. Best validation loss, mean ± sd of 3 seeds (each seed uses different training texts); lower is better, 1.672 before fine-tuning.

| Training texts | No GTL        | GTL, general  | Random (general) | GTL, maths        | Random (maths) |
|----------------|---------------|---------------|------------------|-------------------|----------------|
| 5              | 1.600 ± 0.020 | 1.609 ± 0.016 | 1.611 ± 0.016    | **1.525 ± 0.022** | 1.610 ± 0.014  |
| 50             | 1.411 ± 0.002 | 1.443 ± 0.001 | 1.444 ± 0.002    | **1.355 ± 0.003** | 1.445 ± 0.001  |
| 200            | 1.310 ± 0.004 | 1.338 ± 0.002 | 1.337 ± 0.002    | **1.298 ± 0.001** | 1.339 ± 0.000  |

- Maths guidance beat plain fine-tuning in all 9 runs: 0.075, 0.057 and 0.012 lower loss at 5, 50 and 200 texts. Its random mask is worse than plain training, so the gain comes from which weights the scouts chose.
- General guidance did not transfer: worse than plain fine-tuning at every size, and within 0.003 of its own random mask.
- The two matrices are almost unrelated (correlation 0.05; 12% top-10% overlap, chance 10%).

Full report with charts, settings and dataset links: [GTL report](https://claude.ai/artifact/5Kkoi7u8kBLE7WLt7GEyhj).

To run the experiments again (one 6 GB GPU; the scripts skip what is already done):

```bash
bash scripts/run_exp2_general_scouts.sh   # 6 general Pile scouts -> guidance/general.pt, then seed-0 runs (~2.5 h)
bash scripts/run_exp3_fair_rerun.sh       # 6 maths scouts, same recipe -> guidance/maths_fair.pt, 5 methods x 3 sizes x 3 seeds (~11 h)
python scripts/make_report.py --outputs outputs_fair --maths guidance/maths_fair.pt \
    --stats outputs_fair/report_stats.json --out outputs_fair/report.html   # the report page
```

## Documents

| File | What it is |
|---|---|
| [arXiv 2303.16154](https://arxiv.org/abs/2303.16154) | The GTL paper (Nikolić, Andrić, Nikolić 2023) |
| `docs/Why Adam cancels the guidance.png` | Graph: why multiplying the gradient does not work with Adam |
| GTL library v0.2.0 (not in this repo, shared privately) | The fixed GTL library, with `CHANGES_AND_BUGS.md`; needed only by `notebooks/` |
| `docs/MULTI_GPU_GUIDE.md` | Step by step on rented GPUs: model, datasets, reusable guidance matrix, publishing |
| `docs/GTL_MEMORY_TABLE.md` | GPU memory per model and context length; when distributed training is needed |
| [GTL report](https://claude.ai/artifact/5Kkoi7u8kBLE7WLt7GEyhj) | Results: general vs maths guidance on 5/50/200 maths texts, 3 seeds, with charts and dataset links (built by `scripts/make_report.py`) |
| `notebooks/README.md` | The single-GPU notebooks and their run order |

## Files

```
gtl_fsdp/
  config.py       settings: YAML + key=value overrides (typos are an error)
  distributed.py  process group (NCCL on GPU, gloo on CPU), seeds, logging
  data.py         load + tokenize, padding -> -100, equal batches on every rank
  model.py        load a HF model on "meta", shard with FSDP2, load weights from rank 0, save
  gtl.py          the guidance: split across GPUs like the weights, applied after AdamW
  guidance.py     build guidance from scouts / shuffle it (random mask) / print stats
  train.py        the trainer (scouts and experiments)
configs/          experiment.yaml, scout.yaml, smollm2_small_gpu.yaml
scripts/          train_scouts.sh, build_guidance.sh, run_experiment.sh, summarize.py   (general workflow)
                  run_exp2_general_scouts.sh, run_exp3_fair_rerun.sh                  (the experiments above)
                  make_report.py + report_template.html, plot_results.py, memory_table.py
tests/            test_pipeline_cpu.py (tiny model, FSDP2, all GTL checks; GPU, or CPU with torch >= 2.7)
```

## Install

```bash
pip install -r requirements.txt
```

Put your Hugging Face token in a `.env` file in this folder (never in the code):

```
HF_TOKEN=hf_...
```

## Check it works (about 1 minute)

```bash
GTL_TEST_GPU=1 GTL_TEST_NPROC=1 python tests/test_pipeline_cpu.py   # 1 GPU (passes on the RTX 4050, torch 2.6)
GTL_TEST_GPU=1 python tests/test_pipeline_cpu.py                    # 2 GPUs: also checks the guidance split
python tests/test_pipeline_cpu.py                                   # CPU, 2 processes: needs torch >= 2.7
```

FSDP2 has no CPU support in torch 2.6, so with the pinned torch the test needs a GPU. It trains 2 scouts with
FSDP2, builds the guidance, and checks that frozen weights stay exactly frozen, that weights move in
proportion to their guidance (and that the old "grad" way does not), that the validation loss excludes
padding, and that tied embeddings stay tied.

## The full workflow

1. **Scouts** (normal runs, no guidance, saved in float32):
   ```bash
   NGPU=4 bash scripts/train_scouts.sh
   ```
2. **Guidance matrix** (CPU) and its random-mask version:
   ```bash
   bash scripts/build_guidance.sh
   ```
3. **Experiment**: baseline vs GTL vs random mask, 3 seeds each, then a summary:
   ```bash
   NGPU=4 bash scripts/run_experiment.sh
   NGPU=4 bash scripts/run_experiment.sh data.max_train_samples=10 output_dir=outputs_10docs   # little data
   ```

**Small GPU first (6 GB):** the same steps with SmolLM2-135M:

```bash
NGPU=1 MODEL=HuggingFaceTB/SmolLM2-135M OUT=outputs_small bash scripts/train_scouts.sh
MODEL=HuggingFaceTB/SmolLM2-135M OUT=outputs_small bash scripts/build_guidance.sh
NGPU=1 CONFIG=configs/smollm2_small_gpu.yaml bash scripts/run_experiment.sh
```

The scouts of the small run use `configs/scout.yaml` with the SmolLM2 model; lower `train.batch_size`
or `data.max_length` there if you run out of memory.

**Many GPUs, a new model (Granite 4.1-3B) and a reusable guidance matrix:** see `docs/MULTI_GPU_GUIDE.md`
(configs `granite4_scout.yaml`, `granite4_experiment.yaml`); GPU memory per model and context: `docs/GTL_MEMORY_TABLE.md`.

**One run by hand:**

```bash
torchrun --nproc_per_node=4 -m gtl_fsdp.train --config configs/experiment.yaml \
    run_name=gtl_s0 seed=0 gtl.mode=update gtl.guidance_path=guidance/guidance.pt
```

**SLURM (several nodes):**

```bash
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --rdzv_backend=c10d \
    --rdzv_endpoint=$(scontrol show hostnames $SLURM_NODELIST | head -n1):29500 \
    -m gtl_fsdp.train --config configs/experiment.yaml run_name=gtl_s0 gtl.mode=update gtl.guidance_path=guidance/guidance.pt
```

On several nodes, the guidance file and `outputs/` must be on a shared file system.

## How GTL works here

- **Guidance format:** a `.pt` file with `{parameter name: tensor}`, the same names as `model.named_parameters()`.
- **Splitting:** every rank memory-maps the file and keeps only the slice for its own shard
  (cut like the weight's own shard), so there is no communication. Extra memory per GPU:
  2 float32 copies of its own shard (guidance + the weights before the step).
- **`gtl.mode`:** `off` (normal training), `update` (the Adam fix, use this), or `grad` (multiply the gradient,
  the paper's way; kept only to compare with the old results).
- **Tied embeddings** (Llama 3.2): `lm_head` and `embed_tokens` stay one shared matrix with one guidance tensor.
- Weights without guidance train freely (a NOTE lists them at the start).

## Reading the results

`python scripts/summarize.py outputs` prints the mean and spread of the best validation loss per method.

- GTL **works** only if it beats **both** `baseline` and `random`, by more than the seed spread.
- GTL better than baseline but not than random: limiting the updates helps (less overfitting), but the
  scouts' choice of weights adds nothing.
- The paper expects GTL to help most with **little data** (`data.max_train_samples=10` or `50`).

## Limits

- Full fine-tuning of Hugging Face causal LMs only (Llama, Granite, Qwen3, Mistral, SmolLM, ...; not yet Qwen3.5, see docs/MULTI_GPU_GUIDE.md).
- No resume from a crash (each run is short; rerun it). Each run saves only `metrics.json` unless `train.save` is set.
- Real runs so far: SmolLM2-135M on one 6 GB GPU (the experiments above). The pipeline test passes on 1 GPU. Not yet run on 2+ GPUs.
