#!/usr/bin/env bash
# Step 0 without Docker (agentic_prefill/README.md, "Node without Docker"): the host's facts and what the next steps
# need of it, before any install. Seconds; changes nothing. The GPU check runs once SGLang is installed
# (02_check_gpus.sh).
#     bash agentic_prefill/native/00_check_host.sh
# Writes $IV_DATA/native/results/node/host-<time>/ and ends with the warnings, if any: each names what to fix.
set -uo pipefail
source "$(dirname "$0")/env.sh"
OUT=$IV_RESULTS/node/host-$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
echo "== host facts -> $OUT"
record() {   # record <file> <command...>: the command's output, or its failure, in the file
    local file=$1; shift
    { echo "\$ $*"; "$@" 2>&1 || echo "(exit $?)"; } > "$OUT/$file"
}
record nvidia_smi.txt nvidia-smi
record nvidia_smi_q.txt nvidia-smi -q
record topology.txt nvidia-smi topo -m
record p2p_read.txt nvidia-smi topo -p2p r
record nvlink_status.txt nvidia-smi nvlink -s
record gpus.csv nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,power.limit,clocks.max.sm,driver_version,compute_cap --format=csv
record driver_module.txt cat /proc/driver/nvidia/version
record fabricmanager.txt systemctl status nvidia-fabricmanager --no-pager
record nvcc.txt "$IV_CUDA_HOME/bin/nvcc" --version
record nvcc_on_path.txt nvcc --version
record gcc.txt gcc --version
record libcuda.txt ldconfig -p
record glibc.txt ldd --version
record lscpu.txt lscpu
record memory.txt free -g
record disk.txt df -h "$IV_DATA"
record os.txt uname -a
record os_release.txt cat /etc/os-release

DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
GPU_NAMES=$(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | sed 's/^ *//')
FREE_GB=$(df -BG --output=avail "$IV_DATA" | tail -1 | tr -dc 0-9)
# An 8-GPU A100 board links its GPUs through NVSwitches, which need nvidia-fabricmanager: without it CUDA does not
# start (error 802). GPU0's row of `nvidia-smi topo -m` shows its links (NV12 to each GPU through the switches).
FABRIC_MANAGER=$(systemctl is-active nvidia-fabricmanager 2>/dev/null || true)
CUDA_RELEASE=$(cuda_toolkit_release)
PATH_NVCC_RELEASE=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
COMPAT_LIBCUDA=$(compat_libcuda)
echo "driver $DRIVER; $GPU_COUNT GPUs: $GPU_NAMES"
echo "fabric manager: ${FABRIC_MANAGER:-unknown}"
echo "GPU0 links: $(grep -m1 '^GPU0' "$OUT/topology.txt" | tr -s ' \t' ' ')"
echo "free on $IV_DATA: ${FREE_GB} GB (need ~${IV_MIN_FREE_GB})"
echo "CUDA toolkit at $IV_CUDA_HOME: ${CUDA_RELEASE:-none}; nvcc on PATH: ${PATH_NVCC_RELEASE:-none}; $(gcc --version 2>/dev/null | head -1); $(ldd --version | head -1)"
if [ -n "$COMPAT_LIBCUDA" ]; then
    echo "libcuda: $COMPAT_LIBCUDA, newer than driver $DRIVER (kept as it is): first on LD_LIBRARY_PATH for SGLang" \
         "(forward compatibility); 02_check_gpus.sh checks that CUDA $IV_CUDA_VERSION runs with it"
else
    echo "libcuda: the loader's, $(ldconfig -p | sed -n 's/.*libcuda\.so\.1 .*=> //p' | head -1) (no newer one in" \
         "IV_CUDA_COMPAT_DIR=$IV_CUDA_COMPAT_DIR); 02_check_gpus.sh checks that CUDA $IV_CUDA_VERSION runs with it"
fi
echo "uv: $(uv --version 2>/dev/null || echo none); cargo: $(command -v cargo || echo none); git: $(git --version 2>/dev/null || echo none)"
echo "SGLang checkout $IV_SGLANG_SRC: $(git -C "$IV_SGLANG_SRC" log -1 --format='%h %s' 2>/dev/null || echo none)"

WARNINGS=()
[ "$GPU_COUNT" -eq 8 ] || WARNINGS+=("expected 8 GPUs, found $GPU_COUNT")
grep -q "A100-SXM4-80GB" <<< "$GPU_NAMES" || WARNINGS+=("expected A100-SXM4-80GB GPUs")
[ "${FREE_GB:-0}" -ge "$IV_MIN_FREE_GB" ] || WARNINGS+=("only ${FREE_GB} GB free on $IV_DATA: set IV_DATA to a larger disk")
grep -q "NV[0-9]" "$OUT/topology.txt" || WARNINGS+=("no NVLink (NV#) entry in nvidia-smi topo -m")
[ "$FABRIC_MANAGER" = active ] || WARNINGS+=("nvidia-fabricmanager is ${FABRIC_MANAGER:-unknown}: the NVSwitches need it running")
[ "$CUDA_RELEASE" = "$IV_CUDA_VERSION" ] || WARNINGS+=("no CUDA $IV_CUDA_VERSION toolkit at $IV_CUDA_HOME (found: ${CUDA_RELEASE:-none}; nvcc on PATH: ${PATH_NVCC_RELEASE:-none}): SGLang's JIT kernels need a $IV_CUDA_VERSION nvcc, as its wheels are CUDA $IV_CUDA_VERSION builds (CUDA 12.0-12.3 also refuse gcc newer than 12). Set IV_CUDA_HOME, or install the toolkit alone without root, no driver: NVIDIA's runfile, sh cuda_${IV_CUDA_VERSION}.*_linux.run --silent --toolkit --toolkitpath=\$HOME/cuda-$IV_CUDA_VERSION, then IV_CUDA_HOME=\$HOME/cuda-$IV_CUDA_VERSION")
command -v uv > /dev/null || WARNINGS+=("no uv (step 1 makes the venv with it): curl -LsSf https://astral.sh/uv/install.sh | sh")
command -v git > /dev/null || WARNINGS+=("no git: the SGLang checkout's commit is read with it")
command -v cargo > /dev/null || WARNINGS+=("no cargo: step 1 can only install a wheel built elsewhere; to build it here: curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal (step 1 then builds with the checkout's pinned Rust, rust/rust-toolchain.toml)")
for WARNING in "${WARNINGS[@]}"; do echo "warning: $WARNING"; done
echo
echo "host facts in $OUT; ${#WARNINGS[@]} warning(s)"
