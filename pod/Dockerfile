# check=skip=InvalidDefaultArgInFrom
# The study's image (PLAN §6.1, D11 revised 2026-10-21): SGLang v0.5.22 pinned by digest, what it lacks, and the
# two checkouts the pod runs. Each checkout is a one-commit clone: `git describe` names the code of every run, and
# no history ships in the image, which is public. Built by `bash pod/deploy.sh image <simulator_checkout>` from a
# staging directory holding the two clones as interference-validation/ and thunderagent-replay/ (pod/README.md).
ARG SGLANG_IMAGE
# SGLANG_IMAGE blank? Build with `bash pod/deploy.sh image <simulator_checkout>`: it passes the digest of
# configs/engine.yaml and assembles the build context. A plain `docker build` of this repository cannot work.
FROM ${SGLANG_IMAGE}
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ARG REPOSITORY
ARG SIMULATOR_CHECKOUT

# What the image lacks (configs/pod.yaml), before the checkouts so that a code change rebuilds neither: the extra
# packages under the image's own pins, and nccl-tests (PF2) for every platform's GPU, built against the NCCL torch
# loads (its pip package ships libnccl.so.2 only), not the image's system one.
COPY interference-validation/configs/pod.yaml /tmp/pod.yaml
RUN config() { python3 -c 'import sys, yaml; value = yaml.safe_load(open("/tmp/pod.yaml"))[sys.argv[1]]; \
print(" ".join(map(str, value)) if isinstance(value, list) else value)' "$1"; }; \
    PYTHON=$(config python); \
    uv pip install --no-cache --python "$PYTHON" -c "$(config constraints_file)" $(config extra_packages); \
    NCCL_PACKAGE=$("$PYTHON" -c 'import nvidia.nccl; print(nvidia.nccl.__path__[0])'); \
    BUILD=$(mktemp -d); \
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$(config nccl_tests_tag)" \
        https://github.com/NVIDIA/nccl-tests "$BUILD/src"; \
    mkdir -p "$BUILD/nccl/lib" "$(config nccl_tests_dir)"; \
    ln -s "$NCCL_PACKAGE/include" "$BUILD/nccl/include"; \
    ln -s "$NCCL_PACKAGE/lib/libnccl.so.2" "$BUILD/nccl/lib/libnccl.so"; \
    GENCODES=$(for CAPABILITY in $(config nccl_tests_compute_capabilities); do \
        echo -n "-gencode=arch=compute_$CAPABILITY,code=sm_$CAPABILITY "; done); \
    make -C "$BUILD/src" -j "$(nproc)" MPI=0 CUDA_HOME=/usr/local/cuda NCCL_HOME="$BUILD/nccl" \
        NVCC_GENCODE="$GENCODES" > "$BUILD/make.log" || { tail -n 40 "$BUILD/make.log"; exit 1; }; \
    cp "$BUILD"/src/build/*_perf "$(config nccl_tests_dir)/"; \
    rm -rf "$BUILD" /tmp/pod.yaml

# The checkouts at the paths configs/pod.yaml names (deploy.sh passes them), and the plugins installed editable
# into SGLang's Python, so that `pod/deploy.sh update` moves them forward without a rebuild. The build fails if
# SGLang is not the version and commit configs/engine.yaml pins (PF4 checks the engine again), or if SGLang would
# not find the plugins' entry point.
COPY interference-validation ${REPOSITORY}
COPY thunderagent-replay ${SIMULATOR_CHECKOUT}
RUN PYTHON=$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["python"])' \
        "$REPOSITORY/configs/pod.yaml"); \
    uv pip install --no-cache --python "$PYTHON" --no-deps -e "$REPOSITORY"; \
    "$PYTHON" -c 'import os, sys, yaml, sglang; from importlib.metadata import entry_points; \
engine = yaml.safe_load(open(sys.argv[1])); \
assert sglang.__version__ == engine["sglang_version"], sglang.__version__; \
assert os.environ["SGLANG_BUILD_COMMIT"] == engine["sglang_commit"], os.environ["SGLANG_BUILD_COMMIT"]; \
assert "ivsg" in [entry.name for entry in entry_points(group="sglang.srt.plugins")], "ivsg plugin not registered"' \
        "$REPOSITORY/configs/engine.yaml"

# NVIDIA's entrypoint stays (its driver check) and runs this. The pod needs no start command: its template sets
# PLATFORM and STAGE (pod/entrypoint.sh).
WORKDIR ${REPOSITORY}
CMD ["bash", "pod/entrypoint.sh"]
