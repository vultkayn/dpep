#!/usr/bin/env bash
# Step 2 on the node: the long-lived container every later step runs in, then its setup (container_setup.sh).
# Bind mounts: this checkout at /opt/interference-validation (a `git pull` or a new copy on the host reaches the
# container at once; no image rebuild), the host's Hugging Face hub (IV_HF_HUB) as the container's, so that the
# weights the host downloads (03_download_model.sh) are the container's, and the data directory's JIT caches, tuned
# MoE configs and results, so that a new container finds the compiled kernels of the last one.
#     bash agentic_prefill/node/02_start_container.sh          # starts it, or sets up the running one again
#     bash agentic_prefill/node/02_start_container.sh --new    # removes the container first (not the data)
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [ "${1:-}" = --new ] && docker inspect "$IV_CONTAINER" > /dev/null 2>&1; then
    docker rm -f "$IV_CONTAINER"
fi
mkdir -p "$IV_DATA"/{cache/sm_80,moe_configs,results}
# The hub made by the host's user: one docker had to make would be root's, and the host's hf could not write it.
mkdir -p "$IV_HF_HUB"
if ! container_running; then
    docker rm "$IV_CONTAINER" > /dev/null 2>&1 || true   # a stopped one: its setup is redone below
    # --ipc=host: NCCL's and SGLang's shared memory, and the admission gates under /dev/shm; --network host: the
    # client reaches the server on 127.0.0.1:30000 (configs/engine.yaml server_url). NVIDIA's entrypoint stays.
    docker run -d --name "$IV_CONTAINER" --gpus "$IV_GPUS" --ipc=host --network host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -v "$IV_REPO:$C_REPO" -v "$IV_HF_HUB:$C_HF/hub" -v "$IV_DATA/results:$C_RESULTS" \
        -v "$IV_DATA/cache/sm_80:$C_CACHE" -v "$IV_DATA/moe_configs:$C_MOE_CONFIGS" \
        "$IV_IMAGE" sleep infinity
fi
docker exec -i "$IV_CONTAINER" bash "$C_REPO/agentic_prefill/node/container_setup.sh"
echo "container $IV_CONTAINER ready; a shell in it: docker exec -it $IV_CONTAINER bash -c 'source $C_ENV_FILE; cd $C_REPO; exec bash'"
