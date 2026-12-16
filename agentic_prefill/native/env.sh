# shellcheck shell=bash disable=SC2034  # sourced: its variables are the scripts'
# The 8xA100 node's layout without Docker (agentic_prefill/README.md, "Node without Docker"), sourced by the scripts
# of agentic_prefill/native/. SGLang (native.yaml's build of the user's SGLang) lives in a uv virtual environment on
# the host, every process runs as the host's user, and this checkout runs from where it is. Every variable may be set
# before sourcing to move it.
#   IV_REPO        this checkout (default: the checkout holding this file)
#   IV_DATA        the node's data directory, IV_MIN_FREE_GB free. This path keeps all of its files under
#                  $IV_DATA/native, apart from node/'s Docker layout (root's files, results of another SGLang):
#                  venv/ (SGLang's environment), wheels/ (the SGLang wheels built or given, flashinfer-cubin's if
#                  copied there), cache/ (every JIT cache), moe_configs/ (the tuned fused-MoE configs), results/
#                  (every run), pip_freeze.txt (the install)
#   IV_HF_HUB      the Hugging Face hub the weights are downloaded into and read from, offline (shared with node/'s;
#                  default: where the host's hf puts them, HF_HUB_CACHE, else $HF_HOME/hub, else
#                  ~/.cache/huggingface/hub)
#   IV_SGLANG_SRC  the user's SGLang checkout at native.yaml's commit: the wheel's source (01_install_sglang.sh) and
#                  the MoE tuning script (04_tune_moe.sh)
#   IV_CUDA_HOME   a CUDA toolkit of native.yaml's cuda_version, for SGLang's JIT kernels, its bin/ ahead of PATH
#                  (default: CUDA_HOME, else /usr/local/cuda-<cuda_version>, the node's CUDA 13.0 toolkit, user,
#                  2026-12-08). Not the nvcc 12.0 on the node's PATH, older than the CUDA 13.0 the wheels run
#   IV_CUDA_COMPAT_DIR  NVIDIA's forward-compatibility libcuda for native.yaml's cuda_version (default:
#                  /usr/local/cuda-<cuda_version>/compat, the node's: libcuda.so.580.159.04, the one its working CUDA
#                  13.0 programs load, user, 2026-12-08). Put first on LD_LIBRARY_PATH only if its libcuda is newer
#                  than the host's driver (compat_libcuda), which then cannot run CUDA <cuda_version> itself. The
#                  driver itself (575.57.08 on the node) is never changed
IV_REPO=${IV_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
IV_DATA=${IV_DATA:-$HOME/dpep-iv-data}
IV_HF_HUB=${IV_HF_HUB:-${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}}
IV_SGLANG_SRC=${IV_SGLANG_SRC:-$HOME/sglang-atom-prefill-delayer}
IV_MIN_FREE_GB=${IV_MIN_FREE_GB:-250}

_native_value() { sed -n "s/^$1: *\"\{0,1\}\([^ #\"]*\).*/\1/p" "$IV_REPO/agentic_prefill/native/native.yaml"; }
IV_SGLANG_COMMIT=$(_native_value sglang_commit)
IV_PYTHON_VERSION=$(_native_value python_version)
IV_CUDA_VERSION=$(_native_value cuda_version)
IV_FLASHINFER_CUBIN_INDEX=$(_native_value flashinfer_cubin_index)
IV_MOONCAKE_VERSION=$(_native_value mooncake_version)
IV_CUDA_HOME=${IV_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda-$IV_CUDA_VERSION}}
IV_CUDA_COMPAT_DIR=${IV_CUDA_COMPAT_DIR:-/usr/local/cuda-$IV_CUDA_VERSION/compat}

IV_NATIVE=$IV_DATA/native
IV_VENV=$IV_NATIVE/venv
IV_PYTHON=$IV_VENV/bin/python
IV_WHEELS=$IV_NATIVE/wheels
IV_CACHE=$IV_NATIVE/cache
IV_MOE_CONFIGS=$IV_NATIVE/moe_configs
IV_RESULTS=$IV_NATIVE/results

# The environment of every process that runs SGLang or the driver: the venv first on PATH, every JIT cache under
# IV_CACHE (FlashInfer's is <FLASHINFER_WORKSPACE_BASE>/.cache/flashinfer), the weights offline, the CUDA toolkit for
# SGLang's JIT kernels, IV_CUDA_COMPAT_DIR's libcuda if the driver needs it (compat_libcuda), this checkout importable
# (client/, analysis/, agentic_prefill/; the ivsg plugins are installed).
activate_runtime() {
    # No proxy: these processes talk to 127.0.0.1 alone (the weights are offline), and with the node's http(s)_proxy
    # set the E2 smoke engine never became ready (user, 2026-12-09). A download kept in a runtime script goes through
    # with_proxy, with the proxy the script started with.
    local name
    IV_PROXY_ENV=()
    for name in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY; do
        [ -z "${!name:-}" ] || IV_PROXY_ENV+=("$name=${!name}")
        unset "$name"
    done
    mkdir -p "$IV_CACHE"/{triton,sglang,inductor,cuda} "$IV_MOE_CONFIGS/configs" "$IV_RESULTS"
    export TRITON_CACHE_DIR=$IV_CACHE/triton
    export FLASHINFER_WORKSPACE_BASE=$IV_CACHE
    export SGLANG_CACHE_DIR=$IV_CACHE/sglang
    export TORCHINDUCTOR_CACHE_DIR=$IV_CACHE/inductor
    export CUDA_CACHE_PATH=$IV_CACHE/cuda
    export HF_HUB_CACHE=$IV_HF_HUB
    export HF_HUB_OFFLINE=1
    export CUDA_HOME=$IV_CUDA_HOME
    export PYTHONPATH=$IV_REPO
    export VIRTUAL_ENV=$IV_VENV
    [ -z "$(compat_libcuda)" ] || export LD_LIBRARY_PATH=$IV_CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    export PATH=$IV_VENV/bin:$IV_CUDA_HOME/bin:$PATH
}

# A command with the proxy the script started with, which activate_runtime unset: a download after it.
with_proxy() {
    env ${IV_PROXY_ENV[@]+"${IV_PROXY_ENV[@]}"} "$@"
}

# IV_CUDA_COMPAT_DIR's libcuda (libcuda.so.<driver version>) if processes must load it: its driver branch is newer
# than the host's, which then cannot run CUDA <cuda_version> itself (forward compatibility). Nothing otherwise: no
# such library, or a host driver at least as new, which must not be shadowed by an older compat libcuda.
compat_libcuda() {
    local library version driver
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
    for library in "$IV_CUDA_COMPAT_DIR"/libcuda.so.*.*; do
        [ -e "$library" ] || continue
        version=${library##*/libcuda.so.}
        if [ "${version%%.*}" -gt "${driver%%.*}" ] 2>/dev/null; then echo "$library"; fi
        return 0
    done
}

# Whether a version or a wheel's file name names native.yaml's commit: setuptools-scm's local part +g<hash> (a prefix
# of the commit), without the date a dirty tree adds (+g<hash>.d<yyyymmdd>).
names_pinned_commit() {   # names_pinned_commit <version | wheel file>
    [[ $(basename "$1") =~ \+g([0-9a-f]{7,})(\.d[0-9]{8})?([-.]|$) ]] || return 1
    [ -z "${BASH_REMATCH[2]}" ] && [[ $IV_SGLANG_COMMIT == "${BASH_REMATCH[1]}"* ]]
}

# The installed SGLang's version, or nothing if the venv has none.
installed_sglang_version() {
    [ -x "$IV_PYTHON" ] && "$IV_PYTHON" -c 'import importlib.metadata as m; print(m.version("sglang"))' 2>/dev/null
}

# Fails (with the step to run) unless the venv holds native.yaml's SGLang build.
require_pinned_sglang() {
    local version
    version=$(installed_sglang_version) || true
    if [ -z "$version" ]; then
        echo "no SGLang in $IV_VENV: bash agentic_prefill/native/01_install_sglang.sh" >&2; return 1
    fi
    if ! names_pinned_commit "$version"; then
        echo "the installed SGLang $version is not native.yaml's commit ${IV_SGLANG_COMMIT:0:12}:" \
             "bash agentic_prefill/native/01_install_sglang.sh" >&2
        return 1
    fi
}

# Fails (with the step to run) unless the venv holds native.yaml's Mooncake, which E4's servers send KV with.
require_mooncake() {
    local version
    version=$("$IV_PYTHON" -c 'import importlib.metadata as m; print(m.version("mooncake-transfer-engine-cuda13"))' \
              2>/dev/null) || true
    [ "$version" = "$IV_MOONCAKE_VERSION" ] \
        || { echo "Mooncake ${version:-is not installed} in $IV_VENV, not native.yaml's $IV_MOONCAKE_VERSION:" \
                  "bash agentic_prefill/native/05_install_mooncake.sh" >&2; return 1; }
}

# Fails unless the SGLang checkout is at native.yaml's commit, with no change to a tracked file.
require_pinned_checkout() {
    local head
    head=$(git -C "$IV_SGLANG_SRC" rev-parse HEAD 2>/dev/null) \
        || { echo "no SGLang checkout at $IV_SGLANG_SRC: set IV_SGLANG_SRC (README, \"Node without Docker\")" >&2; return 1; }
    [ "$head" = "$IV_SGLANG_COMMIT" ] \
        || { echo "$IV_SGLANG_SRC is at ${head:0:12}, not native.yaml's ${IV_SGLANG_COMMIT:0:12}:" \
                  "git -C $IV_SGLANG_SRC checkout $IV_SGLANG_COMMIT" >&2; return 1; }
    [ -z "$(git -C "$IV_SGLANG_SRC" status --porcelain --untracked-files=no)" ] \
        || { echo "$IV_SGLANG_SRC has uncommitted changes: commit them and pin the new commit in native.yaml" >&2; return 1; }
}

# The CUDA toolkit's release (e.g. 13.0), or nothing if IV_CUDA_HOME has no nvcc.
cuda_toolkit_release() {
    "$IV_CUDA_HOME/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p'
}
