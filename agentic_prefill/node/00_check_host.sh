#!/usr/bin/env bash
# Step 0 on the node (agentic_prefill/README.md, "Node"): the host's facts, then the GPU check inside the SGLang image
# (gpu_smoke.py: CUDA contexts, matmul, Triton JIT, NCCL all-reduce). Needs the image (01_pull_image.sh pulls
# it; this script pulls it too if it is missing). Takes ~3 min once the image is local (estimate).
#     bash agentic_prefill/node/00_check_host.sh
# Writes $IV_DATA/results/node/host-<time>/ and ends with PASSED or FAILED. The terminal's lines are the report.
set -uo pipefail
source "$(dirname "$0")/env.sh"
OUT=$IV_DATA/results/node/host-$(date +%Y%m%d_%H%M%S)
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
record docker_version.txt docker version
record docker_info.txt docker info
record lscpu.txt lscpu
record memory.txt free -g
record disk.txt df -h "$IV_DATA"
record os.txt uname -a

DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
GPU_NAMES=$(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | sed 's/^ *//')
FREE_GB=$(df -BG --output=avail "$IV_DATA" | tail -1 | tr -dc 0-9)
# An 8-GPU A100 board links its GPUs through NVSwitches, which need nvidia-fabricmanager: without it CUDA does not
# start (error 802). GPU0's row of `nvidia-smi topo -m` shows its links (NV12 to each GPU through the switches).
FABRIC_MANAGER=$(systemctl is-active nvidia-fabricmanager 2>/dev/null || true)
echo "driver $DRIVER; $GPU_COUNT GPUs: $GPU_NAMES"
echo "fabric manager: ${FABRIC_MANAGER:-unknown}"
echo "GPU0 links: $(grep -m1 '^GPU0' "$OUT/topology.txt" | tr -s ' \t' ' ')"
echo "free on $IV_DATA: ${FREE_GB} GB (need ~${IV_MIN_FREE_GB})"
WARNINGS=()
[ "$GPU_COUNT" -eq 8 ] || WARNINGS+=("expected 8 GPUs, found $GPU_COUNT")
grep -q "A100-SXM4-80GB" <<< "$GPU_NAMES" || WARNINGS+=("expected A100-SXM4-80GB GPUs")
[ "${FREE_GB:-0}" -ge "$IV_MIN_FREE_GB" ] || WARNINGS+=("only ${FREE_GB} GB free on $IV_DATA: set IV_DATA to a larger disk")
if [ "${DRIVER%%.*}" -lt 580 ] 2>/dev/null; then
    WARNINGS+=("driver $DRIVER is older than R580: the image's CUDA 13.0 needs forward compatibility, which NVIDIA does not support on R575; the GPU check below decides")
fi
if grep -q "NV[0-9]" "$OUT/topology.txt"; then :; else WARNINGS+=("no NVLink (NV#) entry in nvidia-smi topo -m"); fi
[ "$FABRIC_MANAGER" = active ] || WARNINGS+=("nvidia-fabricmanager is ${FABRIC_MANAGER:-unknown}: the NVSwitches need it running")
for WARNING in "${WARNINGS[@]}"; do echo "warning: $WARNING"; done

if ! docker info > /dev/null 2>&1; then
    echo "FAILED: docker is not usable: $(docker info 2>&1 > /dev/null | grep -m1 .)"
    exit 1
fi
echo "== the image $IV_IMAGE"
if ! docker image inspect "$IV_IMAGE" > /dev/null 2>&1; then
    echo "not local: pulling (~20 GB, once)"
    docker pull "$IV_IMAGE" || { echo "FAILED: docker pull $IV_IMAGE"; exit 1; }
fi
docker image inspect "$IV_IMAGE" --format '{{.Id}} {{.Created}}' > "$OUT/image.txt"

echo "== GPU check inside the image (CUDA contexts, matmul, Triton, NCCL over $GPU_COUNT GPUs)"
# NVIDIA's entrypoint stays: it sets up the image's CUDA compat libraries when the host driver is older.
docker run --rm --gpus "$IV_GPUS" --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$IV_REPO/agentic_prefill/node:/iv_node:ro" -v "$OUT:/iv_out" "$IV_IMAGE" \
    bash -c "nvidia-smi > /iv_out/nvidia_smi_in_container.txt 2>&1; ls -la /usr/local/cuda/compat > /iv_out/cuda_compat_in_container.txt 2>&1; \
             $C_PYTHON /iv_node/gpu_smoke.py /iv_out/gpu_smoke.json" 2>&1 | tee "$OUT/gpu_smoke.log"
STATUS=${PIPESTATUS[0]}

echo
if [ "$STATUS" -eq 0 ]; then
    echo "PASSED: host facts and GPU check in $OUT (${#WARNINGS[@]} warning(s) above)"
else
    echo "FAILED (status $STATUS): the FAIL lines above; everything in $OUT"
fi
exit "$STATUS"
