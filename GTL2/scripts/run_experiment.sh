#!/usr/bin/env bash
# The fair comparison: normal training vs GTL vs random mask, each with 3 seeds.
#   NGPU=4 bash scripts/run_experiment.sh
#   NGPU=1 CONFIG=configs/smollm2_small_gpu.yaml bash scripts/run_experiment.sh
# Extra settings go at the end, e.g.:  bash scripts/run_experiment.sh data.max_train_samples=10
set -euo pipefail
NGPU=${NGPU:-1}
CONFIG=${CONFIG:-configs/experiment.yaml}
SEEDS=${SEEDS:-"0 1 2"}
for s in $SEEDS; do
  torchrun --nproc_per_node="$NGPU" -m gtl_fsdp.train --config "$CONFIG" run_name="baseline_s$s" seed="$s" gtl.mode=off "$@"
  torchrun --nproc_per_node="$NGPU" -m gtl_fsdp.train --config "$CONFIG" run_name="gtl_s$s" seed="$s" \
    gtl.mode=update gtl.guidance_path=guidance/guidance.pt "$@"
  torchrun --nproc_per_node="$NGPU" -m gtl_fsdp.train --config "$CONFIG" run_name="random_s$s" seed="$s" \
    gtl.mode=update gtl.guidance_path=guidance/guidance_random.pt "$@"
done
python scripts/summarize.py "$(python -c "import yaml,sys; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
