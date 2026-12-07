#!/usr/bin/env bash
# Inside the container, at every start (02_start_container.sh runs it): pod/bootstrap.sh's caches and environment
# without sshd or the weights, then the ivsg plugins installed editable into SGLang's Python and the checks of
# pod/Dockerfile (SGLang's version and commit as configs/engine.yaml pins them, the plugins' entry point).
# Idempotent.
set -euo pipefail
NODE_DIR=$(cd "$(dirname "$0")" && pwd)
source "$NODE_DIR/env.sh"   # the container-side paths (C_*); IV_REPO resolves to the mounted checkout

# Every cache in its directory, on the host's disk through the bind mount (PLAN §6.1). FlashInfer's JIT cache is
# <FLASHINFER_WORKSPACE_BASE>/.cache/flashinfer.
mkdir -p "$C_CACHE"/{triton,sglang,inductor,cuda,.cache/flashinfer} "$C_MOE_CONFIGS/configs" "$C_HF/hub" "$C_RESULTS"
# The image's kernel references into the hub, which is the host's (02_start_container.sh mounts it): handed back to
# the hub's owner, the host's user, so that none of its entries is root's.
cp -r --update=none /root/.cache/huggingface/hub/. "$C_HF/hub/" 2>/dev/null || true
for ENTRY in /root/.cache/huggingface/hub/*; do
    [ -e "$ENTRY" ] && chown -R "$(stat -c %u:%g "$C_HF/hub")" "$C_HF/hub/$(basename "$ENTRY")" 2>/dev/null || true
done
cat > "$C_ENV_FILE" <<ENV
export TRITON_CACHE_DIR=$C_CACHE/triton
export FLASHINFER_WORKSPACE_BASE=$C_CACHE
export SGLANG_CACHE_DIR=$C_CACHE/sglang
export TORCHINDUCTOR_CACHE_DIR=$C_CACHE/inductor
export CUDA_CACHE_PATH=$C_CACHE/cuda
export HF_HOME=$C_HF
export HF_HUB_OFFLINE=1
export PYTHONPATH=$C_REPO
export PYTHONPYCACHEPREFIX=$C_CACHE/pycache   # no root-owned __pycache__ in the host's checkout
export PATH=$(dirname "$C_PYTHON"):\$PATH
ENV
grep -qxF "source $C_ENV_FILE" /root/.bashrc || echo "source $C_ENV_FILE" >> /root/.bashrc
# shellcheck source=/dev/null
source "$C_ENV_FILE"
mkdir -p /root/.triton /root/.cache
ln -sfn "$C_CACHE/triton" /root/.triton/cache
ln -sfn "$C_CACHE/.cache/flashinfer" /root/.cache/flashinfer
if [ ! -L /root/.cache/sglang ]; then   # the image's own entries first; a rerun in this container finds the link
    cp -r --update=none /root/.cache/sglang/. "$C_CACHE/sglang/" 2>/dev/null || true
    rm -rf /root/.cache/sglang && ln -s "$C_CACHE/sglang" /root/.cache/sglang
fi

# The plugins, editable: a change of the host's checkout reaches the next engine start. Without build isolation if
# SGLang's Python has setuptools (no network needed), else uv fetches it.
if "$C_PYTHON" -c 'import setuptools' 2>/dev/null; then
    uv pip install --quiet --python "$C_PYTHON" --no-deps --no-build-isolation -e "$C_REPO"
else
    uv pip install --quiet --python "$C_PYTHON" --no-deps -e "$C_REPO"
fi
# The build's files in the checkout (gitignored) back to the host user who owns it, not root.
chown -R "$(stat -c %u:%g "$C_REPO")" "$C_REPO"/*.egg-info "$C_REPO/build" 2>/dev/null || true
"$C_PYTHON" - "$C_REPO/configs/engine.yaml" <<'PY'
import os, sys, yaml, sglang
from importlib.metadata import entry_points
engine = yaml.safe_load(open(sys.argv[1]))
assert sglang.__version__ == engine["sglang_version"], ("SGLang", sglang.__version__, "expected", engine["sglang_version"])
assert os.environ.get("SGLANG_BUILD_COMMIT") == engine["sglang_commit"], ("SGLang commit", os.environ.get("SGLANG_BUILD_COMMIT"))
assert "ivsg" in [entry.name for entry in entry_points(group="sglang.srt.plugins")], "ivsg plugin not registered"
import ivsg.forward_gate  # noqa: F401  (imports without SGLang's scheduler loaded)
print(f"SGLang {sglang.__version__} ({engine['sglang_commit'][:12]}), ivsg plugins registered")
PY
git config --global --add safe.directory "$C_REPO" 2>/dev/null || true   # the checkout belongs to the host's user
echo "checkout: $(git -C "$C_REPO" describe --always --dirty --abbrev=12 2>/dev/null || echo 'not a git checkout')"
du -sh "$C_CACHE"/* "$C_CACHE/.cache"/* 2>/dev/null | sed 's/^/cache: /'
echo "container setup done"
