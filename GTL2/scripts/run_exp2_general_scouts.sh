#!/usr/bin/env bash
# Experiment 2 (laptop, RTX 4050 6 GB, SmolLM2-135M, one seed):
#   6 scouts on 6 NON-maths Pile domains, 1000 texts each (500 steps, batch 2, 1024 tokens)
#   -> "general" guidance + its random-mask version
#   -> fine-tune on 5 / 50 / 200 maths texts: baseline, GTL (general), random mask, (the maths comparison is in run_exp3_fair_rerun.sh)
set -euo pipefail   # run from any folder, with the environment of requirements.txt active
cd "$(dirname "$0")/.."
OUT=outputs_general
MODEL=HuggingFaceTB/SmolLM2-135M
DOMAINS="wikipedia github arxiv pubmed-abstracts stackexchange freelaw"

echo "=== scouts $(date)"
i=0
for d in $DOMAINS; do
  if [ -f "$OUT/scouts/scout_$d/model/config.json" ]; then echo "skip scout_$d (done)"; i=$((i+1)); continue; fi
  torchrun --nproc_per_node=1 --master_port 29531 -m gtl_fsdp.train --config configs/scout.yaml \
    model_name=$MODEL output_dir=$OUT/scouts run_name=scout_$d seed=$i \
    data.dataset=suolyer/pile_$d data.train_split=test data.max_train_samples=1000 data.max_length=1024 \
    train.max_steps=500 train.epochs=1
  i=$((i+1))
done

echo "=== guidance $(date)"
mkdir -p guidance
if [ ! -f guidance/general.pt ]; then
  python -m gtl_fsdp.guidance build --base $MODEL --scouts $OUT/scouts/scout_*/model --out guidance/general.pt --normalize max
  python -m gtl_fsdp.guidance shuffle --input guidance/general.pt --out guidance/general_random.pt --seed 0
fi

run() {  # run <size> <name> <epochs> [overrides...]
  local n=$1 name=$2 ep=$3; shift 3
  if [ -f "$OUT/train_$n/$name/metrics.json" ]; then echo "skip train_$n/$name (done)"; return; fi
  torchrun --nproc_per_node=1 --master_port 29532 -m gtl_fsdp.train --config configs/smollm2_small_gpu.yaml \
    output_dir=$OUT/train_$n run_name=$name seed=0 data.max_train_samples=$n train.epochs=$ep "$@"
}

echo "=== experiment $(date)"
for spec in "5 80" "50 40" "200 25"; do
  set -- $spec; n=$1; ep=$2
  run $n baseline $ep gtl.mode=off
  run $n gtl $ep gtl.mode=update gtl.guidance_path=guidance/general.pt
  run $n random $ep gtl.mode=update gtl.guidance_path=guidance/general_random.pt
done
echo "=== done $(date)"
