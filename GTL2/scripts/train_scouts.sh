#!/usr/bin/env bash
# Train the scouts, one after another, each on its own part of the data.
#   NGPU=4 bash scripts/train_scouts.sh
#   NGPU=1 CONFIG=configs/scout.yaml MODEL=HuggingFaceTB/SmolLM2-135M OUT=outputs_small bash scripts/train_scouts.sh
# Extra settings go at the end, e.g.:  bash scripts/train_scouts.sh train.max_steps=100
set -euo pipefail
NGPU=${NGPU:-1}
CONFIG=${CONFIG:-configs/scout.yaml}
MODEL=${MODEL:-meta-llama/Llama-3.2-1B}
OUT=${OUT:-outputs}
SPLITS=("test[:25%]" "test[25%:50%]" "test[50%:75%]" "test[75%:]")
for i in "${!SPLITS[@]}"; do
  torchrun --nproc_per_node="$NGPU" -m gtl_fsdp.train --config "$CONFIG" \
    model_name="$MODEL" output_dir="$OUT" run_name="scout_$i" seed="$i" data.train_split="${SPLITS[$i]}" "$@"
done
