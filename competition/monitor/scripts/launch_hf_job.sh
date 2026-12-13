#!/usr/bin/env bash
# Launch a Halo classification run on HF Jobs (1x H200). Usage: scripts/launch_hf_job.sh configs/<name>.yaml [timeout]
# Needs: hf CLI logged in as picolo1. Checkpoints land in hf://buckets/picolo1/halo-runs/<output_dir>.
set -euo pipefail
cfg="$1"; timeout="${2:-90m}"; name="$(basename "$cfg" .yaml)"
cd "$(dirname "$0")/.."
export HF_TOKEN="${HF_TOKEN:-$(grep ^HF_TOKEN= .env | cut -d= -f2)}"
hf jobs run --detach --name "$name" --flavor h200 --timeout "$timeout" --secrets HF_TOKEN \
  -e HALO_IN_CONTAINER=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/tmp/hf \
  -v ./configs:/configs:ro -v ./configs:/workspace/competition/monitor/configs:ro -v hf://buckets/picolo1/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- halo launch classification "/configs/$name.yaml" 2>&1 | grep -o 'id=[0-9a-f]*'
