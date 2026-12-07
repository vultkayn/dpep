#!/usr/bin/env bash
# Step 1 on the node: the SGLang image of configs/engine.yaml, by its amd64 digest (~20 GB, once).
#     bash agentic_prefill/node/01_pull_image.sh              # from Docker Hub
#     bash agentic_prefill/node/01_pull_image.sh <image.tar>  # from a `docker save` tar, for a node without registry
#                                                             # access (make it elsewhere: docker pull <ref> &&
#                                                             # docker save <ref> -o sglang-v0.5.22.tar)
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [ $# -ge 1 ]; then
    docker load -i "$1"
else
    docker pull "$IV_IMAGE"
fi
docker image inspect "$IV_IMAGE" --format 'image {{.Id}}, created {{.Created}}' \
    || { echo "the image $IV_IMAGE is not local: a loaded tar must hold that digest"; exit 1; }
