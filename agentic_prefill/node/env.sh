# The 8xA100 node's layout (agentic_prefill/README.md, "Node"), sourced by the node's scripts. The node is operated by
# hand: Docker on the host, one long-lived container of the SGLang image, this checkout and the data bind-mounted
# into it. Every variable may be set before sourcing to move it.
#
# Host side
#   IV_REPO       this checkout on the node (default: the checkout holding this file)
#   IV_DATA       the node's data directory, IV_MIN_FREE_GB free: cache/sm_80/ (JIT caches), moe_configs/ (the
#                 tuned fused-MoE configs), results/ (every run), images/ (saved image tars)
#   IV_HF_HUB     the host's Hugging Face hub: the host downloads the weights into it (03_download_model.sh), the
#                 container reads it as its own hub (default: where the host's hf puts them, HF_HUB_CACHE, else
#                 $HF_HOME/hub, else ~/.cache/huggingface/hub)
#   IV_CONTAINER  the container's name
#   IV_GPUS       docker's --gpus value
# Container side (fixed: the paths configs/pod.yaml and configs/engine.yaml name, so that the code reads the same
# paths on the node as on the RunPod pods)
IV_REPO=${IV_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
IV_DATA=${IV_DATA:-$HOME/dpep-iv-data}
IV_HF_HUB=${IV_HF_HUB:-${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}}
IV_CONTAINER=${IV_CONTAINER:-dpep-iv-agentic}
IV_GPUS=${IV_GPUS:-all}
IV_MIN_FREE_GB=${IV_MIN_FREE_GB:-250}

# The SGLang image the plugins are written against (configs/engine.yaml): pulled by its amd64 digest, so that the
# node runs the bytes the plugins were checked on, whatever the tag points to later.
_engine_value() { sed -n "s/^$1: *\([^ #]*\).*/\1/p" "$IV_REPO/configs/engine.yaml"; }
IV_IMAGE_TAG=${IV_IMAGE_TAG:-$(_engine_value image)}
IV_IMAGE_DIGEST=${IV_IMAGE_DIGEST:-$(_engine_value image_digest_amd64)}
IV_IMAGE=${IV_IMAGE:-${IV_IMAGE_TAG%%:*}@${IV_IMAGE_DIGEST}}

C_REPO=/opt/interference-validation        # configs/pod.yaml repository
C_PYTHON=/opt/sglang/bin/python            # configs/pod.yaml python: the image's environment, SGLang's
C_HF=/workspace/hf                         # configs/pod.yaml hf_home; its hub/ is the host's IV_HF_HUB
C_RESULTS=/workspace/results               # configs/pod.yaml results_dir
C_CACHE=/opt/cache/sm_80                   # configs/platform_a100.yaml cache_dir: every JIT cache
C_MOE_CONFIGS=/workspace/cache/sm_80/moe_configs   # configs/platform_a100.yaml moe_config_dir
C_ENV_FILE=/root/iv_env.sh                 # written by container_setup.sh, sourced by every command run inside

# Docker through sudo when the host's user may not use its socket (not in the docker group): only docker runs as
# root, while the scripts, the host's download and the files they make stay the user's. IV_DOCKER_SUDO=0 or 1 forces
# either. Skipped inside the container, which has no docker.
if [ -z "${IV_DOCKER_SUDO:-}" ] && [ ! -f /.dockerenv ] && command -v docker > /dev/null; then
    _docker_probe=$(docker info 2>&1 > /dev/null || true)
    case "$_docker_probe" in *[Pp]"ermission denied"*) IV_DOCKER_SUDO=1 ;; *) IV_DOCKER_SUDO=0 ;; esac
    unset _docker_probe
fi
if [ "${IV_DOCKER_SUDO:-0}" = 1 ]; then
    docker() { sudo docker "$@"; }
    sudo -v   # the password once, up front, not in the middle of a step's output
fi

# Run a command in the container with the setup's environment, from the checkout.
in_container() {
    docker exec -i "$IV_CONTAINER" bash -c "source $C_ENV_FILE && cd $C_REPO && $*"
}

container_running() {
    [ "$(docker inspect -f '{{.State.Running}}' "$IV_CONTAINER" 2>/dev/null)" = true ]
}
