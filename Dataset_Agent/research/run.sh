#!/usr/bin/env bash
# Run a research module in the research image (GPU). Data lives in <cv-agent>/shared/research.
#   research/run.sh research.grid plan --rq B
#   research/run.sh -d grid-b research.grid run --rq B     # detached container cv-agent-research-grid-b
#   RESEARCH_DOMAIN=uvh research/run.sh research.prepare_uvh   # another domain: data in shared/research/uvh
# Training and labeling cap PyTorch at RESEARCH_VRAM_GB (default 10) of the shared GPU.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
work="$root/shared/research"
mkdir -p "$work/home" "$work/ultralytics"
mode=(--rm)
if [ "${1:-}" = "-d" ]; then
  mode=(-d --name "cv-agent-research-$2")
  shift 2
fi
domain=${RESEARCH_DOMAIN:-coco}
domain_work=/work
[ "$domain" = coco ] || domain_work="/work/$domain"
exec docker run "${mode[@]}" --gpus 1 --shm-size 8g --user "$(id -u):$(id -g)" \
  -e HOME=/work/home -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -e RESEARCH_DOMAIN="$domain" -e RESEARCH_WORK="$domain_work" -e RESEARCH_SHARED=/work \
  -e RESEARCH_VRAM_GB="${RESEARCH_VRAM_GB:-10}" -e RESEARCH_SKIP_LABELERS="${RESEARCH_SKIP_LABELERS:-}" \
  -e HF_HOME=/work/hf -e YOLO_CONFIG_DIR=/work/ultralytics \
  -v "$root/repo/Dataset_Agent:/app" -v "$work:/work" \
  -v "$root/shared/data/lab/coco2017/downloads:/coco-downloads:ro" \
  -w /app cv-agent-research:dev python -m "$@"
