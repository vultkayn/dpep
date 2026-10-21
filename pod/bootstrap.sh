#!/usr/bin/env bash
# Every boot of the study's image (pod/Dockerfile), before any stage: the caches and the environment, sshd, the
# weights. The image holds the code and what SGLang lacks; the network volume holds what a boot downloads and the
# tuned MoE config, so that a second pod on the same volume finds them there; the JIT caches stay on container
# disk, since the volume (geesefs) failed Triton's read after rename (PLAN §6.1).
#     bash pod/bootstrap.sh <platform_name>      (pod/entrypoint.sh runs it)
set -euo pipefail
REPOSITORY=$(cd "$(dirname "$0")/.." && pwd)
PLATFORM=$1
CONFIGS=$REPOSITORY/configs
# shellcheck source=pod/config.sh
source "$REPOSITORY/pod/config.sh"
PYTHON=$(config pod python)
CACHE=$(config "platform_$PLATFORM" cache_dir)
HF_HOME_DIR=$(config pod hf_home)
ENV_FILE=$(config pod env_file)
RESULTS_DIR=$(config pod results_dir)
HOST_KEY_DIR=$(config pod ssh_host_key_dir)

# Every cache in its directory (PLAN §6.1). FlashInfer's JIT cache is <FLASHINFER_WORKSPACE_BASE>/.cache/flashinfer.
mkdir -p "$CACHE"/{triton,sglang,inductor,cuda,.cache/flashinfer} "$(config "platform_$PLATFORM" moe_config_dir)/configs" \
    "$HF_HOME_DIR/hub" "$RESULTS_DIR"
cp -r --update=none /root/.cache/huggingface/hub/. "$HF_HOME_DIR/hub/"   # the image's kernel references, before HF_HOME moves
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
# For interactive shells that did not come through sshd (RunPod's web terminal); ssh sessions get it below.
grep -qxF "source $ENV_FILE" /root/.bashrc || echo "source $ENV_FILE" >> /root/.bashrc
# shellcheck source=/dev/null
source "$ENV_FILE"
# The default home paths, for code that ignores the variables.
mkdir -p /root/.triton /root/.cache
ln -sfn "$CACHE/triton" /root/.triton/cache
ln -sfn "$CACHE/.cache/flashinfer" /root/.cache/flashinfer
if [ ! -L /root/.cache/sglang ]; then   # the image's own entries first; a rerun in this container finds the link
    cp -r --update=none /root/.cache/sglang/. "$CACHE/sglang/" && rm -rf /root/.cache/sglang
    ln -s "$CACHE/sglang" /root/.cache/sglang
fi

# sshd, with the key RunPod passes in PUBLIC_KEY, before the weights so that the first boot's download can be
# watched. Its host keys live on the volume, so that every pod on it shows one fingerprint, and are used from
# /etc/ssh, where they can be made 0600 (the volume refuses chmod). sshd starts every session with an empty
# environment and the image's .bashrc returns early when not interactive, so ~/.ssh/environment hands every
# session, `ssh pod <command>` included, this one: PATH, the caches, HF_HUB_OFFLINE, PYTHONPATH. Without PAM,
# which would put back /etc/environment's PATH.
mkdir -p /root/.ssh /run/sshd "$HOST_KEY_DIR"
echo "${PUBLIC_KEY:?no PUBLIC_KEY: add an SSH public key to the RunPod account}" > /root/.ssh/authorized_keys
chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys
if compgen -G "$HOST_KEY_DIR/ssh_host_*" > /dev/null; then
    cp "$HOST_KEY_DIR"/ssh_host_* /etc/ssh/
fi
ssh-keygen -A
chmod 600 /etc/ssh/ssh_host_*_key
cp --update=none /etc/ssh/ssh_host_* "$HOST_KEY_DIR/"
"$PYTHON" -c 'import os; print("\n".join(f"{name}={value}" for name, value in os.environ.items()
    if name not in ("PWD", "OLDPWD", "SHLVL", "_") and "\n" not in value))' > /root/.ssh/environment
/usr/sbin/sshd -o PermitUserEnvironment=yes -o UsePAM=no

# The weights, once.
MODEL=$(config engine model_path)
if ! "$PYTHON" -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_files_only=True)' "$MODEL" 2>/dev/null; then
    HF_HUB_OFFLINE=0 hf download "$MODEL"
fi

# What every cache holds: a cache left unlinked shows up as a new entry under ~/.cache (PLAN §6.1).
du -sh "$CACHE"/* "$CACHE/.cache"/* /root/.cache/* 2>/dev/null | tee "$RESULTS_DIR/bootstrap_du_$(date +%Y%m%d_%H%M%S).txt"
echo "bootstrap done: $PLATFORM"
