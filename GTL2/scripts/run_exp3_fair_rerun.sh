#!/usr/bin/env bash
# Experiment 3 (laptop, RTX 4050 6 GB, SmolLM2-135M): the fair rerun of experiment 2.
#   Both matrices with ONE recipe: 6 scouts x ~1000 texts x 500 steps (batch 2, 1024 tokens, lr 1e-5).
#     general: the 6 non-maths Pile scouts of experiment 2 (outputs_general/scouts, already this recipe)
#     maths:   6 new scouts on overlapping 52% windows of the dm-mathematics test split (1922 texts)
#   Fine-tune on 5 / 50 / 200 maths texts, 5 methods, 3 seeds; each seed has its own training texts:
#     seed 0: validation[:10%]   seed 1: validation[30%:40%]   seed 2: validation[40%:50%]
#   Validation: the same 200 texts for every run (first 200 of validation[10%:]).
set -euo pipefail   # run from any folder, with the environment of requirements.txt active
cd "$(dirname "$0")/.."
OUT=outputs_fair
MODEL=HuggingFaceTB/SmolLM2-135M
WINDOWS=("0%:52%" "10%:62%" "20%:72%" "30%:82%" "40%:92%" "48%:100%")
POOLS=("validation[:10%]" "validation[30%:40%]" "validation[40%:50%]")

echo "=== maths scouts $(date)"
for i in "${!WINDOWS[@]}"; do
  if [ -f "$OUT/scouts/maths_$i/model/config.json" ]; then echo "skip maths_$i (done)"; continue; fi
  torchrun --nproc_per_node=1 --master_port 29541 -m gtl_fsdp.train --config configs/scout.yaml \
    model_name=$MODEL output_dir=$OUT/scouts run_name=maths_$i seed=$i \
    data.dataset=suolyer/pile_dm-mathematics "data.train_split=test[${WINDOWS[$i]}]" data.max_train_samples=1000 \
    data.max_length=1024 train.max_steps=500 train.epochs=1
done

echo "=== guidance $(date)"
mkdir -p guidance
if [ ! -f guidance/maths_fair.pt ]; then
  python -m gtl_fsdp.guidance build --base $MODEL --scouts $OUT/scouts/maths_*/model --out guidance/maths_fair.pt --normalize max
  python -m gtl_fsdp.guidance shuffle --input guidance/maths_fair.pt --out guidance/maths_fair_random.pt --seed 0
fi

# seed-0 runs of experiment 2 with exactly these settings: reuse them
for n in 5 50 200; do
  for pair in "baseline baseline" "gtl gtl_general" "random random_general"; do
    set -- $pair
    if [ -f outputs_general/train_$n/$1/metrics.json ] && [ ! -f $OUT/train_$n/${2}_s0/metrics.json ]; then
      mkdir -p $OUT/train_$n/${2}_s0 && cp outputs_general/train_$n/$1/* $OUT/train_$n/${2}_s0/
      echo "reused outputs_general/train_$n/$1 as ${2}_s0"
    fi
  done
done

run() {  # run <size> <epochs> <seed> <name> [overrides...]
  local n=$1 ep=$2 s=$3 name=$4; shift 4
  if [ -f "$OUT/train_$n/${name}_s$s/metrics.json" ]; then echo "skip train_$n/${name}_s$s (done)"; return; fi
  torchrun --nproc_per_node=1 --master_port 29542 -m gtl_fsdp.train --config configs/smollm2_small_gpu.yaml \
    output_dir=$OUT/train_$n run_name=${name}_s$s seed=$s "data.train_split=${POOLS[$s]}" \
    data.max_train_samples=$n train.epochs=$ep "$@"
}

echo "=== experiment $(date)"
for s in 0 1 2; do
  for spec in "5 80" "50 40" "200 25"; do
    set -- $spec; n=$1; ep=$2
    run $n $ep $s baseline       gtl.mode=off
    run $n $ep $s gtl_general    gtl.mode=update gtl.guidance_path=guidance/general.pt
    run $n $ep $s random_general gtl.mode=update gtl.guidance_path=guidance/general_random.pt
    run $n $ep $s gtl_maths      gtl.mode=update gtl.guidance_path=guidance/maths_fair.pt
    run $n $ep $s random_maths   gtl.mode=update gtl.guidance_path=guidance/maths_fair_random.pt
  done
done
echo "=== done $(date)"
