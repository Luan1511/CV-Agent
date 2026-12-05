#!/usr/bin/env bash
# Run a research module in the research image (GPU). Data lives in <cv-agent>/shared/research.
#   research/run.sh research.grid plan --rq B
#   research/run.sh -d grid-b research.grid run --rq B     # detached container cv-agent-research-grid-b
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
work="$root/shared/research"
mkdir -p "$work/home" "$work/ultralytics"
mode=(--rm)
if [ "${1:-}" = "-d" ]; then
  mode=(-d --name "cv-agent-research-$2")
  shift 2
fi
exec docker run "${mode[@]}" --gpus 1 --shm-size 8g --user "$(id -u):$(id -g)" \
  -e HOME=/work/home -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e RESEARCH_WORK=/work \
  -e HF_HOME=/work/hf -e YOLO_CONFIG_DIR=/work/ultralytics \
  -v "$root/repo/Dataset_Agent:/app" -v "$work:/work" \
  -v "$root/shared/data/lab/coco2017/downloads:/coco-downloads:ro" \
  -w /app cv-agent-research:dev python -m "$@"
