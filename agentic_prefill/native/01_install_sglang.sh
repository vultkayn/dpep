#!/usr/bin/env bash
# Step 1 without Docker (agentic_prefill/README.md, "Node without Docker"): SGLang in a uv virtual environment on the
# host ($IV_DATA/native/venv), installed from a wheel of native.yaml's commit of the user's SGLang; every dependency
# is a prebuilt wheel from PyPI. Then FlashInfer's precompiled kernels (as in the image), the ivsg plugins (editable:
# a change of this checkout reaches the next engine start), and checks. Idempotent; a new pin in native.yaml installs
# its build over the old one.
#     bash agentic_prefill/native/01_install_sglang.sh              # builds the wheel from IV_SGLANG_SRC, once
#     bash agentic_prefill/native/01_install_sglang.sh <sglang.whl> # a wheel of the pinned commit built elsewhere
# The wheel holds SGLang's Rust extensions (radix tree, server), compiled for one CPython (native.yaml's) and linked
# against the build host's glibc: build it on this node, or on a host with the same Python and a glibc no newer than
# this node's. Building it needs cargo (00_check_host.sh says how to get it) and takes ~10-20 min (estimate); the
# install downloads ~15 GB of wheels (estimate). Through a PyPI mirror: set UV_DEFAULT_INDEX (or UV_INDEX_URL);
# flashinfer-cubin still comes from flashinfer.ai's index (its links download from github.com), unless its wheel was
# copied into $IV_DATA/native/wheels from a host that reaches it.
set -euo pipefail
source "$(dirname "$0")/env.sh"
command -v uv > /dev/null || { echo "no uv: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
mkdir -p "$IV_WHEELS"
PYTHON_TAG=cp${IV_PYTHON_VERSION/./}
pinned_wheel() {   # the wheel of the pinned commit for native.yaml's Python in IV_WHEELS, if any (one commit,
    local candidate  # one version: one file name per Python)
    for candidate in "$IV_WHEELS"/sglang-*-"$PYTHON_TAG"-*.whl; do
        [ -e "$candidate" ] && names_pinned_commit "$candidate" && { echo "$candidate"; return 0; }
    done
    return 0   # none: an empty answer, not a failure (set -e)
}
venv_version() {   # venv_version <distribution>: its version in the venv, or nothing if not installed
    "$IV_PYTHON" -c 'import importlib.metadata as m, sys; print(m.version(sys.argv[1]))' "$1" 2>/dev/null || true
}

if [ $# -ge 1 ]; then
    WHEEL=$(realpath "$1")
else
    require_pinned_checkout
    WHEEL=$(pinned_wheel)
    if [ -z "$WHEEL" ]; then
        # The checkout's Rust (rust/rust-toolchain.toml): rustup reads that file only under rust/, while setup.py runs
        # cargo from python/, where the user's default toolchain, if any, would build. rustup installs it at first use.
        RUSTUP_TOOLCHAIN=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$IV_SGLANG_SRC/rust/rust-toolchain.toml")
        export RUSTUP_TOOLCHAIN
        cargo --version > /dev/null 2>&1 || { echo "no cargo of Rust $RUSTUP_TOOLCHAIN to build the wheel: see" \
                                                    "00_check_host.sh's warning, or give a wheel built elsewhere" >&2; exit 1; }
        # The version (scripts/release/get_version_tag.py) counts from SGLang's highest v* tag: without the tags or the
        # full history it falls back to 0.0.0.dev0, which names no commit.
        if [ "$(git -C "$IV_SGLANG_SRC" rev-parse --is-shallow-repository)" = true ] \
                || [ -z "$(git -C "$IV_SGLANG_SRC" tag -l 'v[0-9]*' | head -1)" ]; then
            echo "$IV_SGLANG_SRC lacks SGLang's history or v* tags, which the wheel's version counts from:" \
                 "git -C $IV_SGLANG_SRC fetch --tags --unshallow https://github.com/sgl-project/sglang.git" \
                 "(--unshallow only in a shallow clone)" >&2
            exit 1
        fi
        echo "== building SGLang ${IV_SGLANG_COMMIT:0:12} from $IV_SGLANG_SRC for Python $IV_PYTHON_VERSION," \
             "$(cargo --version) -> $IV_WHEELS"
        uv build --wheel --python "$IV_PYTHON_VERSION" --out-dir "$IV_WHEELS" "$IV_SGLANG_SRC/python"
        WHEEL=$(pinned_wheel)
        [ -n "$WHEEL" ] || { echo "the build made no wheel of ${IV_SGLANG_COMMIT:0:12} in $IV_WHEELS" >&2; exit 1; }
    fi
fi
names_pinned_commit "$WHEEL" \
    || { echo "$(basename "$WHEEL") is not a clean build of native.yaml's commit ${IV_SGLANG_COMMIT:0:12}" >&2; exit 1; }
[[ $(basename "$WHEEL") == *-"$PYTHON_TAG"-* ]] \
    || { echo "$(basename "$WHEEL") is not built for Python $IV_PYTHON_VERSION (native.yaml)" >&2; exit 1; }

echo "== $(basename "$WHEEL") into $IV_VENV"
[ -x "$IV_PYTHON" ] || uv venv --seed --python "$IV_PYTHON_VERSION" "$IV_VENV"
uv pip install --python "$IV_PYTHON" "$WHEEL"
FLASHINFER_VERSION=$(venv_version flashinfer-python)
# flashinfer-cubin at flashinfer's version: already in the venv; else its wheel in IV_WHEELS, copied there from a host
# that reaches flashinfer.ai (the node's proxy blocks it); else from flashinfer.ai's index, as PyPI's stops at 0.6.9.
# --default-index overrides a mirror given as UV_DEFAULT_INDEX or UV_INDEX_URL (--index-url would yield to
# UV_DEFAULT_INDEX); an extra index (UV_INDEX, UV_EXTRA_INDEX_URL) would be searched first and, holding an older
# flashinfer-cubin, would hide flashinfer.ai's.
CUBIN_WHEEL=
for candidate in "$IV_WHEELS"/flashinfer_cubin-"$FLASHINFER_VERSION"-*.whl; do
    [ -e "$candidate" ] && CUBIN_WHEEL=$candidate
done
if [ "$(venv_version flashinfer-cubin)" = "$FLASHINFER_VERSION" ]; then
    echo "flashinfer-cubin $FLASHINFER_VERSION: already installed"
elif [ -n "$CUBIN_WHEEL" ]; then
    uv pip install --python "$IV_PYTHON" --no-deps "$CUBIN_WHEEL"
elif ! env -u UV_INDEX -u UV_EXTRA_INDEX_URL uv pip install --python "$IV_PYTHON" --no-deps \
        --default-index "$IV_FLASHINFER_CUBIN_INDEX" "flashinfer-cubin==$FLASHINFER_VERSION"; then
    echo "no flashinfer-cubin $FLASHINFER_VERSION from $IV_FLASHINFER_CUBIN_INDEX: on a host that reaches it," \
         "download flashinfer_cubin-$FLASHINFER_VERSION-py3-none-any.whl (~1.8 GB for 0.7.5.post1; its link is on" \
         "$IV_FLASHINFER_CUBIN_INDEX/flashinfer-cubin/), copy it into $IV_WHEELS, and rerun this script" >&2
    exit 1
fi
uv pip install --python "$IV_PYTHON" --no-deps -e "$IV_REPO"
uv pip freeze --python "$IV_PYTHON" > "$IV_NATIVE/pip_freeze.txt"

echo "== checks"
activate_runtime
python - <<'PY'
import importlib
import importlib.metadata as metadata
import importlib.util
import os
import platform
import sys
import sysconfig
from importlib.metadata import entry_points

import sglang
import torch

versions = ", ".join(f"{name} {metadata.version(name)}"
                     for name in ("sglang-kernel", "flashinfer-python", "flashinfer-cubin", "triton", "transformers"))
print(f"SGLang {sglang.__version__}; torch {torch.__version__} (CUDA {torch.version.cuda}); {versions}")
# Triton compiles its CUDA launchers at an engine's first kernel against the venv's Python's headers, found as
# triton/runtime/build.py finds them. A uv-managed Python has them; a system one may not (Ubuntu's, without
# python3.X-dev), and SGLang would then fail only once the engine starts.
scheme = sysconfig.get_default_scheme()
python_h = os.path.join(sysconfig.get_paths(scheme="posix_prefix" if scheme == "posix_local" else scheme)["include"],
                        "Python.h")
assert os.path.exists(python_h), (
    f"no {python_h}, which Triton compiles against: sudo apt install python{sys.version_info.major}."
    f"{sys.version_info.minor}-dev, or a uv-managed Python: rm -rf {sys.prefix}, then rerun this script with"
    " UV_PYTHON_PREFERENCE=only-managed")
print(f"Python {platform.python_version()} ({sys.base_prefix}): headers for Triton at {python_h}")
assert "ivsg" in [entry.name for entry in entry_points(group="sglang.srt.plugins")], "ivsg plugin not registered"

# Every SGLang attribute the plugins hook, by its dotted path: they were written against SGLang v0.5.22's internals.
from ivsg import dispatch_log, forward_gate, mock_prefix, pd_log, steplog  # noqa: F401


def resolve(target: str) -> object:
    """The object a hook target names: its longest importable module prefix, then attributes."""
    parts = target.split(".")
    for split in range(len(parts) - 1, 0, -1):
        try:
            found = importlib.import_module(".".join(parts[:split]))
        except ModuleNotFoundError:
            continue
        for name in parts[split:]:
            found = getattr(found, name)
        return found
    raise ModuleNotFoundError(target)


targets = sorted({mock_prefix.ADD_ONE_REQ_TARGET, mock_prefix.CACHED_PREFIX_TARGET,
                  dispatch_log.TOTAL_TOKENS_SCHEDULER_TARGET, *steplog.HOOK_TARGETS, *steplog.ATOM_AFTER_HOOKS,
                  *steplog.TCP_SLO_AROUND_HOOKS, *pd_log.HOOK_TARGETS})
missing = []
for target in targets:
    try:
        resolve(target)
    except (ImportError, AttributeError) as error:
        missing.append(f"{target}: {error!r}")
assert not missing, ("hook targets this SGLang lacks", missing)
print(f"ivsg plugins registered; their {len(targets)} hook targets resolve")
# Without its Rust radix tree, SGLang falls back to the Python one (mem_cache/unified_cache/tree_core_registry.py), a
# different cache than the image runs.
assert importlib.util.find_spec("sglang.srt.mem_cache.rust_tree_core.mem_cache") is not None, \
    "the wheel lacks the Rust TreeCore: rebuild it with cargo"
print("Rust TreeCore: bundled")
PY
echo "SGLang $(installed_sglang_version) installed in $IV_VENV (pip freeze in $IV_NATIVE/pip_freeze.txt);" \
     "next: bash agentic_prefill/native/02_check_gpus.sh"
