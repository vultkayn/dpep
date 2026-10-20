#!/usr/bin/env bash
# The stock image made ready for client/run_stages.py (PLAN §6.1, D11), at every boot: SGLang's version,
# the caches on the volume, the packages, the weights, nccl-tests, sshd. A second boot, or a second pod on
# the same volume, finds the caches, the weights and nccl-tests there. Run as the pod's start command:
#     bash /workspace/interference-validation/pod/bootstrap.sh <platform_name>; sleep infinity
set -euo pipefail
REPOSITORY=$(cd "$(dirname "$0")/.." && pwd)
PLATFORM=$1
# A value of configs/<file>.yaml; lists space-separated.
config() { python3 -c 'import sys, yaml; value = yaml.safe_load(open(sys.argv[1]))[sys.argv[2]]
print(" ".join(map(str, value)) if isinstance(value, list) else value)' "$REPOSITORY/configs/$1.yaml" "$2"; }
PYTHON=$(config pod python)
CACHE=$(config "platform_$PLATFORM" cache_dir)
HF_HOME_DIR=$(config pod hf_home)
ENV_FILE=$(config pod env_file)

# SGLang's version, as the image pinned by digest should have it (D11; PF4 checks it again).
[ "$("$PYTHON" -c 'import sglang; print(sglang.__version__)')" = "$(config engine sglang_version)" ]
[ "$SGLANG_BUILD_COMMIT" = "$(config engine sglang_commit)" ]

# Every cache on the volume (PLAN §6.1). FlashInfer's JIT cache is <FLASHINFER_WORKSPACE_BASE>/.cache/flashinfer.
mkdir -p "$CACHE"/{triton,sglang,inductor,cuda,.cache/flashinfer} "$(config "platform_$PLATFORM" moe_config_dir)/configs" \
    "$HF_HOME_DIR/hub" "$(config pod results_dir)"
cp -rn /root/.cache/huggingface/hub/. "$HF_HOME_DIR/hub/"   # the image's kernel references, before HF_HOME moves
cat > "$ENV_FILE" <<ENV
export TRITON_CACHE_DIR=$CACHE/triton
export FLASHINFER_WORKSPACE_BASE=$CACHE
export SGLANG_CACHE_DIR=$CACHE/sglang
export TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export CUDA_CACHE_PATH=$CACHE/cuda
export HF_HOME=$HF_HOME_DIR
export HF_HUB_OFFLINE=1
export PYTHONPATH=$(config pod simulator_checkout):$REPOSITORY
ENV
grep -qxF "source $ENV_FILE" /root/.bashrc || echo "source $ENV_FILE" >> /root/.bashrc
# shellcheck source=/dev/null
source "$ENV_FILE"
# The default home paths, for code that ignores the variables.
mkdir -p /root/.triton /root/.cache
ln -sfn "$CACHE/triton" /root/.triton/cache
ln -sfn "$CACHE/.cache/flashinfer" /root/.cache/flashinfer
if [ ! -L /root/.cache/sglang ]; then   # the image's own entries first; a rerun in this container finds the link
    cp -rn /root/.cache/sglang/. "$CACHE/sglang/" && rm -rf /root/.cache/sglang && ln -s "$CACHE/sglang" /root/.cache/sglang
fi

# Packages: what the image lacks, under its own pins; the plugins, whose entry point SGLang loads (pyproject.toml).
# shellcheck disable=SC2046
uv pip install --python "$PYTHON" -c "$(config pod constraints_file)" $(config pod extra_packages)
uv pip install --python "$PYTHON" --no-deps -e "$REPOSITORY"
"$PYTHON" -c 'from importlib.metadata import entry_points
assert "ivsg" in [entry.name for entry in entry_points(group="sglang.srt.plugins")], "ivsg plugin not registered"'

# The weights, once.
MODEL=$(config engine model_path)
if ! "$PYTHON" -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_files_only=True)' "$MODEL" 2>/dev/null; then
    HF_HUB_OFFLINE=0 hf download "$MODEL"
fi

# nccl-tests (PF2), once per architecture, against the NCCL torch loads: the pip package ships libnccl.so.2 only.
NCCL_TESTS_DIR=$CACHE/nccl-tests
if [ ! -x "$NCCL_TESTS_DIR/all_reduce_perf" ]; then
    NCCL_PACKAGE=$("$PYTHON" -c 'import nvidia.nccl; print(nvidia.nccl.__path__[0])')
    BUILD=$(mktemp -d)
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$(config pod nccl_tests_tag)" https://github.com/NVIDIA/nccl-tests "$BUILD/src"
    mkdir -p "$BUILD/nccl/lib"
    ln -s "$NCCL_PACKAGE/include" "$BUILD/nccl/include"
    ln -s "$NCCL_PACKAGE/lib/libnccl.so.2" "$BUILD/nccl/lib/libnccl.so"
    ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
    make -C "$BUILD/src" -j "$(nproc)" MPI=0 CUDA_HOME=/usr/local/cuda NCCL_HOME="$BUILD/nccl" \
        NVCC_GENCODE="-gencode=arch=compute_$ARCH,code=sm_$ARCH" > "$BUILD/make.log"
    mkdir -p "$NCCL_TESTS_DIR"
    cp "$BUILD"/src/build/*_perf "$NCCL_TESTS_DIR/"
    rm -rf "$BUILD"
fi

# sshd, with the key RunPod passes in PUBLIC_KEY.
if [ -n "${PUBLIC_KEY:-}" ]; then
    mkdir -p /root/.ssh /run/sshd
    grep -qxF "$PUBLIC_KEY" /root/.ssh/authorized_keys 2>/dev/null || echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
    chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys
    ssh-keygen -A
    /usr/sbin/sshd
fi

# What every cache holds: a cache left unlinked shows up as a new entry under ~/.cache (PLAN §6.1).
du -sh "$CACHE"/* "$CACHE/.cache"/* /root/.cache/* 2>/dev/null | tee "$(config pod results_dir)/bootstrap_du_$(date +%Y%m%d_%H%M%S).txt"
echo "bootstrap done: $PLATFORM"
