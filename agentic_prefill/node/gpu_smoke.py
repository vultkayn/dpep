"""The node's GPU check, in SGLang's Python: inside the SGLang image (node/00_check_host.sh), or in the native
environment without Docker (native/02_check_gpus.sh). Can SGLang's CUDA 13.0 build run on this node's driver, and
do the GPUs and their links perform as A100-SXM4-80GB on NVLink should?

SGLang ships only CUDA 13.0 builds (v0.5.22, and main since). A host driver older than R580 runs them only
through a CUDA 13 libcuda in user space, NVIDIA's forward-compatibility libraries (the image's, or cuda-compat-13-0
on the library path), which NVIDIA supports on R535 and R570 but not on New Feature Branches such as R575
(docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html). The 8xA100 node keeps its driver 575.57.08
(the user's order) and runs CUDA 13.0 programs on it through /usr/local/cuda-13.0/compat/libcuda.so.580.159.04
(torch 2.11.0+cu130, user, 2026-12-08); native/env.sh puts that directory first on the library path. `nvidia-smi` inside
the container prints the compat library's "CUDA Version: 13.0" without creating a context, so it proves nothing:
this script creates one on every GPU, runs a matmul, JIT-compiles a Triton kernel (the fused MoE's path) and times
an NCCL all-reduce over all GPUs (the expert gathers' library). Its first line names the libcuda it loaded.

    <SGLang's python> gpu_smoke.py <output_json>

Exits 0 if every check passed, 1 otherwise; prints one line per check and writes the measurements to
output_json.
"""
import ctypes
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

MATMUL_SIZE = 8192
MATMUL_REPEATS = 20
MIN_MATMUL_TFLOPS = 150          # A100 bf16 dense peak 312; a healthy GPU measures ~230-280 (estimate)
ALL_REDUCE_BYTES = 256 * 2 ** 20
ALL_REDUCE_REPEATS = 20
MIN_BUS_BANDWIDTH_GBPS = 100     # NVSwitch A100s reach ~230 GB/s bus bandwidth at 256 MiB; PCIe-only ~20 (estimate)
DRIVER_ADVICE = """
SGLang's CUDA 13.0 build could not run with the libcuda this process loaded (the "driver:" line above). The
node's driver stays as it is: on a driver older than R580 (575.57.08 natively supports CUDA 12.9), CUDA 13.0 needs
a CUDA 13 libcuda first on the library path. Take the directory of the one a working CUDA 13 program on this node
loads (grep libcuda /proc/<its pid>/maps; the node's: /usr/local/cuda-13.0/compat), or unpack NVIDIA's
cuda-compat-13-0 package in user space (dpkg -x); in the native environment set IV_CUDA_COMPAT_DIR=<that directory>
(agentic_prefill/native/env.sh, whose default is the node's). An NVSwitch node
also needs nvidia-fabricmanager running. Then rerun this check.
"""


def driver_facts() -> dict:
    """The kernel module's version (the host driver) and the CUDA version of the libcuda the process loads
    (the compat library's when forward compatibility is in use)."""
    facts = {}
    try:
        facts["kernel_module"] = Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
    except OSError as error:
        facts["kernel_module"] = f"unreadable: {error}"
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        version = ctypes.c_int()
        status = libcuda.cuDriverGetVersion(ctypes.byref(version))
        facts["libcuda_cuda_version"] = f"{version.value // 1000}.{version.value % 1000 // 10}" if status == 0 \
            else f"cuDriverGetVersion failed with status {status}"
        facts["libcuda_path"] = next((line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                                      if "libcuda.so" in line), None)
    except OSError as error:
        facts["libcuda_cuda_version"] = f"libcuda.so.1 not loadable: {error}"
    return facts


def device_check(index: int) -> dict:
    """A context on GPU index, its properties, and the bf16 matmul throughput."""
    import torch
    torch.cuda.set_device(index)
    properties = torch.cuda.get_device_properties(index)
    a = torch.randn(MATMUL_SIZE, MATMUL_SIZE, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(MATMUL_SIZE, MATMUL_SIZE, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        a @ b
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(MATMUL_REPEATS):
        a @ b
    end.record()
    torch.cuda.synchronize()
    seconds = start.elapsed_time(end) / 1000 / MATMUL_REPEATS
    return {"index": index, "name": properties.name, "memory_gib": round(properties.total_memory / 2 ** 30, 1),
            "capability": f"{properties.major}.{properties.minor}", "sm_count": properties.multi_processor_count,
            "matmul_tflops": round(2 * MATMUL_SIZE ** 3 / seconds / 1e12, 1)}


def triton_check() -> dict:
    """JIT-compile and run a Triton kernel on GPU 0: the path of the fused MoE and of SGLang's Triton kernels."""
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        tl.store(out_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) + tl.load(y_ptr + offsets, mask=mask), mask=mask)

    # Triton launches on the current device, which device_check left at the last GPU: GPU 0's memory is not
    # accessible from that context, and Triton rejects the pointers ("Pointer argument cannot be accessed from
    # Triton (cpu tensor?)").
    torch.cuda.set_device(0)
    x = torch.arange(4096, device="cuda:0", dtype=torch.float32)
    out = torch.empty_like(x)
    add_kernel[(4,)](x, x, out, x.numel(), BLOCK=1024)
    torch.cuda.synchronize()
    assert torch.equal(out, 2 * x), "Triton kernel computed a wrong result"
    return {"triton_version": triton.__version__}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def all_reduce_worker(rank: int, world_size: int, port: int, results) -> None:
    """One rank of the NCCL all-reduce timing; rank 0 puts the measurement in results."""
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size,
                            device_id=torch.device("cuda", rank))
    tensor = torch.ones(ALL_REDUCE_BYTES // 2, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    for _ in range(ALL_REDUCE_REPEATS):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / ALL_REDUCE_REPEATS
    if rank == 0:
        algorithm_gbps = ALL_REDUCE_BYTES / seconds / 1e9
        results.put({"world_size": world_size, "bytes": ALL_REDUCE_BYTES, "time_ms": round(seconds * 1000, 3),
                     "algorithm_bandwidth_gbps": round(algorithm_gbps, 1),
                     "bus_bandwidth_gbps": round(algorithm_gbps * 2 * (world_size - 1) / world_size, 1),
                     "nccl_version": ".".join(map(str, torch.cuda.nccl.version()))})
    dist.destroy_process_group()


def all_reduce_check(world_size: int) -> dict:
    import torch.multiprocessing as mp
    context = mp.get_context("spawn")
    results = context.Queue()
    mp.start_processes(all_reduce_worker, args=(world_size, free_port(), results), nprocs=world_size,
                       start_method="spawn", join=True)
    return results.get(timeout=10)


def main(output_path: Path) -> int:
    report = {"driver": driver_facts(), "checks": {}, "failures": [], "crashed": []}
    print("driver:", json.dumps(report["driver"]))

    def run(name: str, check, verdict) -> object:
        try:
            result = check()
        except Exception as error:   # noqa: BLE001: every failure is reported, then the script exits 1
            report["failures"].append(f"{name}: {type(error).__name__}: {error}")
            report["checks"][name] = {"error": traceback.format_exc()}
            report["crashed"].append(name)
            print(f"FAIL {name}: {type(error).__name__}: {error}")
            return None
        report["checks"][name] = result
        problem = verdict(result)
        if problem:
            report["failures"].append(f"{name}: {problem}")
        print(("FAIL " if problem else "ok   ") + name + ": " + json.dumps(result) + (f"  <- {problem}" if problem else ""))
        return result

    import torch
    report["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda}
    print("torch:", json.dumps(report["torch"]))
    def device_count() -> dict:
        torch.cuda.init()   # raises the CUDA error (803, 804) that device_count() would hide behind a 0
        return {"count": torch.cuda.device_count()}

    count = run("device_count", device_count, lambda result: None if result["count"] > 0 else "no GPU visible")
    if count and count["count"] > 0:
        for index in range(count["count"]):
            run(f"gpu{index}", lambda index=index: device_check(index),
                lambda result: None if result["matmul_tflops"] >= MIN_MATMUL_TFLOPS
                else f"below {MIN_MATMUL_TFLOPS} TFLOPS")
        run("triton", triton_check, lambda result: None)
        if count["count"] > 1:
            run("nccl_all_reduce", lambda: all_reduce_check(count["count"]),
                lambda result: None if result["bus_bandwidth_gbps"] >= MIN_BUS_BANDWIDTH_GBPS
                else f"bus bandwidth below {MIN_BUS_BANDWIDTH_GBPS} GB/s: NVLink or P2P not in use?")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=1))
    if report["failures"]:
        print(f"\nFAILED: {len(report['failures'])} check(s); report in {output_path}")
        if any(name.startswith(("device_count", "gpu", "triton")) for name in report["crashed"]):
            print(DRIVER_ADVICE)
        return 1
    print(f"\nPASSED: SGLang's CUDA {torch.version.cuda} runs on this node; report in {output_path}")
    return 0


if __name__ == "__main__":
    assert len(sys.argv) == 2, __doc__
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    sys.exit(main(Path(sys.argv[1])))
