#!/usr/bin/env bash
# Step 5 without Docker (E4 only; agentic_prefill/README.md, "E4"): Mooncake's transfer engine, which moves the KV from
# E4's prefill servers to its decode servers, in the venv of step 1. PyPI's CUDA 13 wheel at native.yaml's
# mooncake_version (50 MB), from IV_WHEELS if it was copied there (a node without PyPI), with the versions of every
# other package held. Then it checks that the engine loads: its wheel links the host's RDMA, NUMA and curl libraries, which
# it needs even though the KV goes over NVLink. It changes nothing of the driver. Whether the KV does go over NVLink,
# and how fast, only E4 itself tells: its link probe at every cluster start (e4.yaml engine.min_link_gb_s).
#     bash agentic_prefill/native/05_install_mooncake.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
require_pinned_sglang
MISSING=$("$IV_PYTHON" - <<'PY'
import ctypes

for library, package in (("libibverbs.so.1", "libibverbs1"), ("libmlx5.so.1", "ibverbs-providers"),
                         ("libnuma.so.1", "libnuma1"), ("libcurl.so.4", "libcurl4t64 (libcurl4 before Ubuntu 24.04)")):
    try:
        ctypes.CDLL(library)
    except OSError:
        print(f"  {library}: {package}")
PY
)
if [ -n "$MISSING" ]; then
    echo "host libraries Mooncake links to are missing (library: Ubuntu package, sudo apt install; none touches the driver):" >&2
    echo "$MISSING" >&2
    exit 1
fi
if "$IV_PYTHON" -c 'import importlib.metadata as m; m.version("mooncake-transfer-engine")' 2> /dev/null; then
    echo "the venv holds mooncake-transfer-engine, the CUDA 12 build, whose files the CUDA 13 one shares:" \
         "uv pip uninstall --python $IV_PYTHON mooncake-transfer-engine, then rerun this script" >&2
    exit 1
fi
REQUIREMENT=mooncake-transfer-engine-cuda13==$IV_MOONCAKE_VERSION
for candidate in "$IV_WHEELS"/mooncake_transfer_engine_cuda13-"$IV_MOONCAKE_VERSION"-cp"${IV_PYTHON_VERSION/./}"-*.whl; do
    [ -e "$candidate" ] && REQUIREMENT=$candidate
done
uv pip freeze --python "$IV_PYTHON" --exclude-editable > "$IV_NATIVE/constraints.txt"
uv pip install --python "$IV_PYTHON" -c "$IV_NATIVE/constraints.txt" "$REQUIREMENT"
uv pip freeze --python "$IV_PYTHON" > "$IV_NATIVE/pip_freeze.txt"
activate_runtime
python - <<'PY'
import importlib.metadata

import torch  # noqa: F401  # first: its wheels hold the libcudart.so.13 the engine links

from mooncake.engine import TransferEngine

TransferEngine()
print(f"Mooncake {importlib.metadata.version('mooncake-transfer-engine-cuda13')}: its transfer engine loads")
PY
echo "next: bash agentic_prefill/native/e4_run.sh smoke"
