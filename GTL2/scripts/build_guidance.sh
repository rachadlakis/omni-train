#!/usr/bin/env bash
# Build the guidance matrix from all scouts, then its random-mask version.
#   bash scripts/build_guidance.sh
#   MODEL=HuggingFaceTB/SmolLM2-135M OUT=outputs_small bash scripts/build_guidance.sh
set -euo pipefail
MODEL=${MODEL:-meta-llama/Llama-3.2-1B}
OUT=${OUT:-outputs}
mkdir -p guidance
python -m gtl_fsdp.guidance build --base "$MODEL" --scouts "$OUT"/scout_*/model --out guidance/guidance.pt --normalize max
python -m gtl_fsdp.guidance shuffle --input guidance/guidance.pt --out guidance/guidance_random.pt --seed 0
