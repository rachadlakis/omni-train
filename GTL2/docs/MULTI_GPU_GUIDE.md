# GTL on several GPUs: a reusable guidance matrix for Granite 4.1-3B

This guide does what the professor proposed: take a **new open model**, build its **guidance matrix once**,
and publish it so that **anyone can fine-tune that model with the ready-made guidance**, without training
scouts. It also includes the test that tells you whether such a reusable matrix actually helps.

The code is the same one you ran on the laptop (`gtl_fsdp/`). FSDP2 splits the model over the GPUs; with one
GPU it simply keeps everything on that GPU. Nothing in the code changes between 1, 4 or 16 GPUs.

---

## 1. Model: IBM Granite 4.1-3B-Base

Newest small open models, checked on Hugging Face on 2026-12-30 (base versions, since GTL here fine-tunes on
plain text):

| Model | Released | Licence | Works with `gtl_fsdp` today? |
|---|---|---|---|
| **`ibm-granite/granite-4.1-3b-base`** (recommended) | Apr 2026 | Apache 2.0 | **yes**: plain transformer like Llama; loads as a text model, 40 blocks found, weight names in its files match |
| `Qwen/Qwen3.5-2B-Base` (also 0.8B, 4B, 9B) | Feb 2026 | Apache 2.0 | **not yet**: see below |
| `ibm-granite/granite-4.0-1b-base` | Oct 2025 | Apache 2.0 | probably (loads as a text model; weight names not checked yet) |
| `mistralai/Ministral-3-3B-Base-2512` | Oct 2025 | Apache 2.0 | no: vision-language class, does not load as a text model |
| `google/gemma-4-E2B` | Mar 2026 | Apache 2.0 | no: loads with its vision and audio parts |
| `LiquidAI/LFM3-1.7B-Base` | Oct 2026 | LFM licence | no: needs custom code that transformers 5.8.1 does not run |
| `meta-llama/Llama-3.2-1B` (old experiments) | Sep 2024 | Llama licence, gated | yes |

**Granite 4.1-3B-Base**: 3.66 B parameters, 40 layers, hidden size 2560, vocabulary 100K, tied embeddings.
- **Pin the exact version.** A guidance matrix only fits the exact weights it was built from. Record this
  revision with the matrix: `dacb9cb9157bec98e99b09f285c92a4d58405c96`. If IBM updates the repo, the old matrix
  no longer matches.
- It needs **2 x 80 GB or 4 x 40 GB GPUs** with GTL (section 5). If you only get one 80 GB GPU, use
  `ibm-granite/granite-4.0-1b-base` (revision `15148e99f8ca689325e2067ba282b23dec6670c7`, fits on one 80 GB GPU
  up to 16K tokens) and check its weight names with the smoke test first.
- Not run yet: the smoke test in section 4.2 checks that it trains, in a few minutes.

**Why not Qwen3.5 (the newest Qwen)?** Three things would need work first:
1. Its files store the text model as `model.language_model.*`, next to a vision part (`model.visual.*`) and an
   extra prediction head (`mtp.*`). The scouts are saved as `model.*`, so `gtl_fsdp.guidance build` would find no
   matching names. A small renaming step in `gtl_fsdp/guidance.py` would fix it.
2. Most of its layers use "linear attention". Without the extra `flash-linear-attention` and `causal-conv1d`
   libraries, transformers falls back to slow plain-PyTorch code.
3. Its 248K vocabulary makes the logits large: more memory at long contexts.

## 2. Data: the Pile subsets (`suolyer/pile_*`)

The same family as the `dm-mathematics` set you already use: same format (`text` column), and each subset has a
**test** split (scouts) and a **validation** split (experiments), so scouts never see the evaluation texts.

Checked to exist (2026-12-30), with the size of the test split:

| Domain | Dataset | Test split |
|---|---|---|
| Encyclopedia | `suolyer/pile_wikipedia` | 54 MB (17,511 texts) |
| Code | `suolyer/pile_github` | 102 MB (18,195 texts) |
| Science | `suolyer/pile_arxiv` | 117 MB |
| Medicine | `suolyer/pile_pubmed-abstracts` | 42 MB |
| Q&A | `suolyer/pile_stackexchange` | 70 MB |
| Law | `suolyer/pile_freelaw` | 82 MB |
| Forums | `suolyer/pile_hackernews` | 8 MB |
| Chat | `suolyer/pile_ubuntu-irc` | 6 MB |
| Maths | `suolyer/pile_dm-mathematics` | 1,922 texts |

Others exist too (books, patents, subtitles, philosophy, Europarl, emails...).

**Why several domains:** a matrix that others reuse must not be tied to one task. One scout per domain gives a
"general" matrix: weights that change in many domains get high guidance.

## 3. The plan, and the test that matters

**What the laptop run found** (SmolLM2-135M, maths target, 3 seeds, see the README): guidance from **maths** scouts
beat plain fine-tuning in all 9 runs, while guidance from six **other** topics was no better than a random mask.
So the Granite run tests both, to see whether the result holds on a larger model:

1. Train one scout per domain (9 scouts), each on 1,000 texts.
2. **General guidance (leave-one-out):** for a target domain (say maths), build the guidance from the **8 other**
   scouts only. This is the test of a reusable matrix: does it help on a task the scouts never saw?
3. **Same-topic guidance:** train 6 extra scouts on the target itself (maths test split, six overlapping windows)
   and build a second matrix from them.
4. Fine-tune on the target with little data (5, 50 and 200 texts), 3 seeds, each seed with different texts:
   **baseline** vs **GTL general** vs **GTL maths**, each GTL with its **random mask**.
5. Repeat for a second target (law or code) if time allows.

Read the result as before: GTL helps only if it beats **both** the baseline and its random mask by more than the
spread between seeds. The **published** matrix is the one built from **all** scouts.

## 4. Step by step on a rented machine

Recommended: **1 machine with 4 GPUs of 80 GB** (A100 80 GB / H100). 4 x 40 GB also works for the scouts.

### 4.1 Setup (once)

```bash
git clone https://github.com/rachadlakis/omni-train.git
cd omni-train/GTL2
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
echo "HF_TOKEN=hf_..." > .env          # your own token; Granite does not need it, but downloads are faster
nvidia-smi                             # check how many GPUs you got
```

### 4.2 Check that the code works on these GPUs (2 minutes)

```bash
GTL_TEST_GPU=1 python tests/test_pipeline_cpu.py        # 2 GPUs: also checks how the guidance is split across GPUs
```

It must end with `ALL TESTS PASSED`. Then one short Granite scout, to check the model loads and fits:

```bash
torchrun --nproc_per_node=4 -m gtl_fsdp.train --config configs/granite4_scout.yaml \
    run_name=smoke train.max_steps=20 train.save=none
```

### 4.3 Scouts (one per domain)

Use the **same number of GPUs for every scout**: the batch per step is `batch_size x number of GPUs`, so a scout on
2 GPUs would not compare with one on 4. With 4 GPUs and batch 2, 125 steps = 1,000 texts.

```bash
NGPU=4
for d in wikipedia github arxiv pubmed-abstracts stackexchange freelaw hackernews ubuntu-irc dm-mathematics; do
  torchrun --nproc_per_node=$NGPU -m gtl_fsdp.train --config configs/granite4_scout.yaml \
      run_name=scout_$d data.dataset=suolyer/pile_$d
done
```

Then the 6 **maths scouts** for the same-topic matrix: the maths test split has only 1,922 texts, so each scout
takes an overlapping window of about 1,000 of them (as in the laptop run):

```bash
W=("0%:52%" "10%:62%" "20%:72%" "30%:82%" "40%:92%" "48%:100%")
for i in 0 1 2 3 4 5; do
  torchrun --nproc_per_node=$NGPU -m gtl_fsdp.train --config configs/granite4_scout.yaml \
      run_name=maths_$i seed=$i data.dataset=suolyer/pile_dm-mathematics "data.train_split=test[${W[$i]}]"
done
```

Each saved scout is ~14.6 GB (float32), so 9 + 6 scouts take ~220 GB of disk.

### 4.4 Guidance matrices (CPU, a few minutes each)

```bash
source .venv/bin/activate && mkdir -p guidance
B=ibm-granite/granite-4.1-3b-base

# leave-one-out: everything except maths (for the maths experiment)
python -m gtl_fsdp.guidance build --base $B \
    --scouts $(ls -d outputs_granite/scout_*/model | grep -v dm-mathematics) --out guidance/granite_no_maths.pt
python -m gtl_fsdp.guidance shuffle --input guidance/granite_no_maths.pt --out guidance/granite_no_maths_random.pt

# same topic: the 6 maths scouts
python -m gtl_fsdp.guidance build --base $B --scouts outputs_granite/maths_*/model --out guidance/granite_maths.pt
python -m gtl_fsdp.guidance shuffle --input guidance/granite_maths.pt --out guidance/granite_maths_random.pt

# the matrix to publish: all domain scouts
python -m gtl_fsdp.guidance build --base $B --scouts outputs_granite/scout_*/model --out guidance/granite_all.pt
```

Check the printed line `Scout weights that changed`: it should be close to 100% (on the laptop: 99.97%).
The builder holds the whole matrix in CPU memory: ~15 GB for Granite 3B.

### 4.5 Experiment on the target (maths here)

Granite 3B needs 2 x 80 GB GPUs per run with GTL, so on a 4-GPU machine two runs go side by side
(GPUs 0,1 and 2,3). Five methods x 3 sizes x 3 seeds = 45 runs; each seed takes its training texts from a
different part of the validation split, and validation stays the same for all runs:

```bash
C=configs/granite4_experiment.yaml
POOLS=("validation[:10%]" "validation[30%:40%]" "validation[40%:50%]")   # training texts per seed
run() {  # run <gpus> <port> <size> <epochs> <seed> <name> [overrides...]
  local gpus=$1 port=$2 n=$3 ep=$4 s=$5 name=$6; shift 6
  [ -f outputs_granite_exp/train_$n/${name}_s$s/metrics.json ] && return    # skip finished runs
  CUDA_VISIBLE_DEVICES=$gpus torchrun --nproc_per_node=2 --master_port $port -m gtl_fsdp.train --config $C \
      output_dir=outputs_granite_exp/train_$n run_name=${name}_s$s seed=$s "data.train_split=${POOLS[$s]}" \
      data.max_train_samples=$n train.epochs=$ep "$@"
}
A="0,1 29501"; B="2,3 29502"
for s in 0 1 2; do
  for spec in "5 80" "50 40" "200 25"; do      # texts, epoch limit (early stopping usually ends sooner)
    set -- $spec; n=$1; ep=$2
    run $A $n $ep $s baseline       gtl.mode=off &
    run $B $n $ep $s gtl_general    gtl.mode=update gtl.guidance_path=guidance/granite_no_maths.pt &
    wait
    run $A $n $ep $s random_general gtl.mode=update gtl.guidance_path=guidance/granite_no_maths_random.pt &
    run $B $n $ep $s gtl_maths      gtl.mode=update gtl.guidance_path=guidance/granite_maths.pt &
    wait
    run $A $n $ep $s random_maths   gtl.mode=update gtl.guidance_path=guidance/granite_maths_random.pt
  done
done
python scripts/make_report.py --outputs outputs_granite_exp --general guidance/granite_no_maths.pt \
    --maths guidance/granite_maths.pt --stats outputs_granite_exp/report_stats.json \
    --out outputs_granite_exp/report.html       # the report page, as for the laptop run
```

Start with seed 0 only (`for s in 0`) to check timing, then add seeds 1 and 2: finished runs are skipped. With 5
texts on 2 GPUs, the sampler repeats one text so both GPUs get 3: the same for every method, so the comparison
stays fair. For another target (law), build `granite_no_freelaw.pt` and law scouts the same way and set
`data.dataset=suolyer/pile_freelaw`. The report page's text describes the laptop run: edit
`scripts/report_template.html` for the new model.

### 4.6 Several machines (SLURM)

Only needed for bigger models. All machines must see the same folder (shared file system) for `outputs_*` and
`guidance/`:

```bash
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --rdzv_backend=c10d \
    --rdzv_endpoint=$(scontrol show hostnames $SLURM_NODELIST | head -n1):29500 \
    -m gtl_fsdp.train --config configs/granite4_scout.yaml run_name=scout_wikipedia data.dataset=suolyer/pile_wikipedia
```

## 5. Memory and time (estimates, not measured yet)

Full table for 9 models x 6 context lengths on 24 / 40 / 80 GB GPUs: `docs/GTL_MEMORY_TABLE.md`
(`python scripts/memory_table.py`).

Per parameter: 16 bytes for training (float32 weights, gradients, 2 AdamW states) + 8 bytes for GTL (the guidance
and the weights before the step), **divided by the number of GPUs**, plus activations and logits that are not
divided. Granite 4.1-3B, 2K tokens, batch 1 per GPU:

| GPUs | Fits with GTL on |
|---|---|
| 1 | no single GPU (~86 GB needed) |
| 2 | 80 GB cards |
| 4 | 40 GB cards |
| 8 | 24 GB cards |

CPU memory: ~30 GB (rank 0 holds the full float32 model when it loads and saves; the guidance builder holds a full
matrix). Disk: ~220 GB scouts (9 domains + 6 maths) + ~15 GB per guidance matrix (half with `--dtype bfloat16`).

Rough time on 4 x A100 80 GB: about 20-40 minutes per scout, so 15 scouts in 5-10 hours. Measure the first scout
and correct these numbers.

## 6. Publishing the guidance matrix

Upload the matrix with a card that says exactly what it fits. Without the base revision it is not reusable.

```bash
hf upload <your-name>/granite-4.1-3b-base-gtl-guidance guidance/granite_all.pt granite_all.pt
```

The README of that repo should give:
- base model `ibm-granite/granite-4.1-3b-base`, revision `dacb9cb9157bec98e99b09f285c92a4d58405c96`;
- scout domains, texts per scout (1,000), steps, batch (2 x 4 GPUs), lr (1e-5), max_length (2048), squared
  differences, normalised by the maximum of each tensor;
- how to use it: `gtl.mode=update gtl.guidance_path=granite_all.pt` (guidance applied to the weight change after
  AdamW), and the leave-one-out results as evidence that it helps.

The file is a plain `{parameter name: tensor}` dictionary, so the professor's library can load it too
(`gtl.load_guidance_matrix`, then `snapshot_parameters` / `apply_guidance_to_update`).

## 7. Checklist

- [x] Laptop run finished and summarised (SmolLM2: general vs maths guidance, 3 seeds; report linked in the README).
- [ ] Rented machine: `ALL TESTS PASSED` on 2 GPUs, Granite smoke scout fits.
- [ ] 9 domain scouts + 6 maths scouts, same steps and GPU count.
- [ ] Leave-one-out matrix + maths matrix, each with its random version.
- [ ] Experiments: baseline / GTL general / random general / GTL maths / random maths on 5, 50 and 200 texts, 3 seeds.
- [ ] Publish `granite_all.pt` with its card, only if leave-one-out GTL beats the random mask.
