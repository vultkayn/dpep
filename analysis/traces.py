"""Per-iteration costs from kernel traces (PLAN §6.5, §7.2): each rank's worker cost A_w, the transfer
phase X_i, the MoE phase M_i, the waits at the collectives, and the time per kernel group. Line numbers
are SGLang v0.5.22's.

A profile window writes one trace per rank into its directory,
<profile_id>-TP-<t>-DP-<attention-DP rank>-EP-<e>.trace.json.gz (profiler_manager.py:343-363), whose
GPU kernels are read here. Every forward runs one MoE gather and one combine per MoE layer on every
rank, an idle one included (dp_attention.py:617-689, layer_boundary/exit.py:75-94), so these
collectives delimit the layers and the forwards: forward k runs from the first kernel after forward
k - 1's last combine to its own last combine. The final norm, LM head and sampling of forward k, which
run after its last combine (scheduler.py:2041-2042), therefore count in forward k + 1, about the same
work; a window's first forward has none, and those of its last are dropped. If a trace starts with the
end of the forward before the window, the layers in excess of a whole number of forwards are dropped.
A collective launched as several kernels (the combine is one ncclReduce per rank, grouped,
pynccl.py:254-271) is merged into one.

Per rank and forward, in ms:
- worker_cost_ms, A_w: per layer, from its first kernel to the start of its gather, summed; layer 0's
  only while the GPU is busy, so an idle period before the forward does not count (rank_layers);
- moe_ms: per layer, from the end of its gather to the start of its combine, summed;
- router_ms and experts_ms, the MoE phase's two named parts, summed over the layers (None if a layer's kernels do
  not show them): the router from its gate's matrix product to the end of the kernel that picks the top-k experts;
  the experts from their first kernel (the rows sorted by expert) to the start of the combine. The rest of moe_ms is
  the gathered rows' copy and norm before the gate, the routing that SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS writes over
  the router's, and launch gaps;
- simulated_routing_ms: that overwrite's kernels alone, 0 without the variable. It runs after the router, whose gate
  and top-k run in full either way (topk.py select_experts, then apply_routing_simulation);
- pre_barrier_router_ms: the router's time before the gathers, inside worker_cost_ms: 0 in SGLang, whose layers
  gather first (qwen3_moe.py: ffn_boundary.prepare, then mlp: gate, top-k, experts), and read from the trace rather
  than assumed;
- per collective, wait = the latest start over the ranks - its start, and transfer = its end - the
  latest start (§7.2); gather_wait_ms, combine_wait_ms and transfer_ms are their sums;
- prefill_attention: FlashInfer's batch prefill kernels in a forward that holds a chunk, the paged one
  (the chunks' cached prefixes and the decodes) and the ragged one (the new tokens): per kernel its ms,
  summed over the layers, and the grid and blocks per SM of its launches, which fit.py's wave law reads.
Per forward: transfer_ms (X_i) and moe_ms (M_i), means over the ranks, and layer_barrier_ms (H6),
Σ_layers max_w (layer's own work) - max_w A_w.
"""
import gzip
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

TRACE_COSTS_FILE = "trace_costs.jsonl"     # in the engine load's run directory: reduce_traces' rows
TRACE_RANK = re.compile(r"-DP-(\d+)-")      # the attention-DP rank in a trace's file name
TRACE_TP_RANK = re.compile(r"-TP-(\d+)-")   # the global TP rank (the GPU) in a trace's file name
GATHER, COMBINE = "moe_gather", "moe_combine"   # the collectives of kernel_classes.yaml, by name, then by position
ATTENTION, MOE_COMPUTE, OTHER = "attention", "moe_compute", "other"   # kernel_classes.yaml's groups
PREFILL_ATTENTION_KERNELS = {"paged": "BatchPrefillWithPagedKVCacheKernel",
                             "ragged": "BatchPrefillWithRaggedKVCacheKernel"}   # name prefixes after "void flashinfer::"
# The router and the experts inside a layer, by kernel name (the census of the A100 node, SGLang main, 2026-12-09:
# route_warp runs once per layer and forward; router_triton and topk_softmax are older builds' and route_radix a
# variant of main's). A GEMM is told by its name here, its place in the layer says whose it is.
ROUTING_KERNEL = re.compile("route_warp|route_radix|router_triton|topk_softmax")     # picks each row's top-k experts
SIMULATED_ROUTING_KERNEL = re.compile("balanced_routing")   # SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS', after the router
# The scheduler's own writes for the next batch, on another stream than the forward's: they land anywhere in a layer.
SCHEDULER_KERNEL = re.compile("write_req_to_token")
EXPERT_KERNEL = re.compile("moe_align|expert_tokens|align_single_token|fused_moe_kernel")
MATRIX_PRODUCT = re.compile("gemm|Gemm|gemv|nvjet|cutlass|xmma|splitKreduce")        # configs/preflight.yaml's
US_PER_MS = 1000


def load_kernel_classes(path: Path) -> list[tuple[str, re.Pattern]]:
    """kernel_classes.yaml: each group with one regex of its kernel-name patterns, in file order."""
    return [(group, re.compile("|".join(patterns))) for group, patterns in yaml.safe_load(path.read_text()).items()]


def kernel_group(name: str, kernel_classes: list[tuple[str, re.Pattern]]) -> str | None:
    """The first group whose patterns match the kernel's name; None if none does."""
    return next((group for group, pattern in kernel_classes if pattern.search(name)), None)


def read_gpu_kernels(trace_path: Path) -> list[dict]:
    """The GPU kernels of a trace (Chrome trace events of category "kernel"), by start time: name,
    start_us, duration_us, grid and blocks_per_sm (the profiler's launch arguments, None if absent)."""
    events = json.loads(gzip.decompress(trace_path.read_bytes()))["traceEvents"]
    return sorted(({"name": event["name"], "start_us": event["ts"], "duration_us": event["dur"],
                    "grid": event.get("args", {}).get("grid"), "blocks_per_sm": event.get("args", {}).get("blocks per SM")}
                   for event in events if event.get("cat") == "kernel"), key=lambda kernel: kernel["start_us"])


def window_trace_paths(trace_dir: Path) -> dict[int, Path]:
    """A window's trace per attention-DP rank: at attention TP > 1, which writes one per GPU, that of the
    replica's first TP rank, whose attention-TP peers run the same batches and the same collectives."""
    paths: dict[int, Path] = {}
    for path in sorted(trace_dir.glob("*.trace.json.gz"), key=lambda path: int(TRACE_TP_RANK.search(path.name).group(1))):
        paths.setdefault(int(TRACE_RANK.search(path.name).group(1)), path)
    return paths


def label_collectives(kernels: list[dict]) -> list[dict]:
    """kernels (each with its `group` by name) with each collective's group set by its position, as SGLang after
    v0.5.22 runs a layer's gather and combine as the same kernels: one TP custom all-reduce each in SUM_LEN mode,
    a reduce-scatter and an all-gather each in MAX_LEN mode at attention TP > 1 (dp_attention.py
    _decode_sum_len_fits_custom_all_reduce, _dp_gather_via_all_gather, dp_reduce_scatter_tensor).

    A MoE phase (moe_compute kernels with no collective between them) holds no collective. The routing kernels do not
    mark one: a router that ran before the gather would hide that gather, and where it runs is for router_interval to
    read. The scheduler's kernels mark nothing: they run beside the forward. Between two MoE phases, the combine is the collectives before the first attention or other kernel (the next layer's norm), the gather
    those after the last attention kernel; any between them are the forward's own (at attention TP > 1 the
    embedding's all-reduce and the LM head's all-gather) and count as other. Without an attention kernel between
    them (an idle rank), the first half is the combine and the second the gather; before the trace's first MoE
    phase they are all gathers, and after its last the combine is those before the final norm; a leftover is other.
    At v0.5.22 these positions give the names' groups."""
    labelled = [dict(kernel) for kernel in kernels]
    segments, collectives, stops, attention, after_moe = [], [], [], [], False
    for index, kernel in enumerate(labelled):
        if SCHEDULER_KERNEL.search(kernel["name"]):
            continue
        if kernel["group"] in (GATHER, COMBINE):
            collectives.append(index)
        elif kernel["group"] == MOE_COMPUTE:
            if ROUTING_KERNEL.search(kernel["name"]) or SIMULATED_ROUTING_KERNEL.search(kernel["name"]):
                continue
            if collectives:
                segments.append((collectives, stops, attention, after_moe, True))
            collectives, stops, attention, after_moe = [], [], [], True
        elif kernel["group"] in (ATTENTION, OTHER):
            stops.append(index)
            if kernel["group"] == ATTENTION:
                attention.append(index)
    if collectives:
        segments.append((collectives, stops, attention, after_moe, False))
    for collectives, stops, attention, after_moe, before_moe in segments:
        if attention:
            labels = [COMBINE if after_moe and index < stops[0] else GATHER if before_moe and index > attention[-1]
                      else OTHER for index in collectives]
        elif after_moe and before_moe:
            half = len(collectives) // 2
            labels = [OTHER] * len(collectives) if len(collectives) % 2 else [COMBINE] * half + [GATHER] * half
        elif before_moe:
            labels = [GATHER] * len(collectives)
        else:   # the last combine, before the final norm
            labels = [COMBINE if not stops or index < stops[0] else OTHER for index in collectives]
        for index, label in zip(collectives, labels):
            labelled[index]["group"] = label
    return labelled


def collective_runs(kernels: list[dict]) -> list[tuple[str, int, int]]:
    """The MoE gathers and combines, in order: (group, index of its first kernel, of its last), a run
    of kernels of one collective group merged. kernels: with their `group`."""
    runs = []
    for index, kernel in enumerate(kernels):
        if kernel["group"] in (GATHER, COMBINE):
            if runs and runs[-1][0] == kernel["group"]:
                runs[-1] = (kernel["group"], runs[-1][1], index)
            else:
                runs.append((kernel["group"], index, index))
    return runs


def split_iterations(kernels: list[dict], forward_cts: list[int], kernel_classes: list[tuple[str, re.Pattern]],
                     moe_layers: int) -> dict[int, list[dict]]:
    """One rank's kernels of a window, per forward (module docstring), each with its `group`.

    forward_cts: the window's forwards, in order. moe_layers: engine.yaml's, gathers per forward.
    Fails if the gathers and combines do not alternate, or are fewer than the forwards need.
    """
    kernels = label_collectives([{**kernel, "group": kernel_group(kernel["name"], kernel_classes)}
                                 for kernel in kernels])
    runs = collective_runs(kernels)
    collectives_per_forward = 2 * moe_layers
    excess = len(runs) - len(forward_cts) * collectives_per_forward   # the end of the forward before the window
    assert excess >= 0, f"{len(runs)} collectives for {len(forward_cts)} forwards of {moe_layers} layers"
    assert [group for group, _, _ in runs[excess:]] == [GATHER, COMBINE] * (len(forward_cts) * moe_layers), \
        "the gathers and combines of the window must alternate"
    forward_kernels, first_index = {}, runs[excess - 1][2] + 1 if excess else 0
    for position, forward_ct in enumerate(forward_cts):
        last_index = runs[excess + (position + 1) * collectives_per_forward - 1][2]
        forward_kernels[forward_ct] = kernels[first_index:last_index + 1]
        first_index = last_index + 1
    return forward_kernels


def busy_us(kernels: list[dict], end_us: float) -> float:
    """The GPU-busy time of kernels (by start time) before end_us, in us: the length of the union of
    their intervals, clipped at end_us, so idle gaps between them do not count."""
    total_us, covered_until_us = 0.0, float("-inf")
    for kernel in kernels:
        start_us = max(kernel["start_us"], covered_until_us)
        stop_us = min(kernel["start_us"] + kernel["duration_us"], end_us)
        total_us += max(stop_us - start_us, 0.0)
        covered_until_us = max(covered_until_us, stop_us)
    return total_us


def router_interval(kernels: list[dict]) -> tuple[float, float] | None:
    """The router's start and end in us among kernels, one layer's before its gather or between its gather and its
    combine, each with its `group`: from the gate's first matrix product (a GEMM and its split's reduce are several
    kernels) after the last attention or norm kernel, to the end of the routing kernel. None without a routing
    kernel, or without a matrix product before it."""
    routing = next((index for index, kernel in enumerate(kernels) if ROUTING_KERNEL.search(kernel["name"])), None)
    if routing is None:
        return None
    gate_start_us = None
    for kernel in reversed(kernels[:routing]):
        if SCHEDULER_KERNEL.search(kernel["name"]):
            continue
        if kernel["group"] in (ATTENTION, OTHER, GATHER, COMBINE) or "rms_norm" in kernel["name"]:
            break
        if MATRIX_PRODUCT.search(kernel["name"]):
            gate_start_us = kernel["start_us"]
    if gate_start_us is None:
        return None
    return gate_start_us, kernels[routing]["start_us"] + kernels[routing]["duration_us"]


def rank_layers(kernels: list[dict]) -> tuple[list[dict], dict[str, float]]:
    """One rank's layers in one forward, each with own_us (its first kernel to its gather's start),
    gather and combine (start_us, end_us), router_us and experts_us (None if not found),
    own_router_us and simulated_routing_us (module docstring); and the rank's time per kernel group in ms, an unmatched
    kernel counting as moe_compute in a MoE phase and as attention_projections elsewhere (GEMMs are
    named alike: a projection before the gather, the router after it; the LM head with them).

    Layer 0's own_us is the GPU-busy time of its segment, not its wall span: the segment starts with the
    previous forward's LM head and sampling, and any idle period between the two forwards (a host stall,
    an idle engine in the replay's continuous tracing) would otherwise count as work. The other layers
    keep their wall span: their gaps are launch gaps of the forward itself.
    """
    span = lambda first, last: (kernels[first]["start_us"],
                                max(k["start_us"] + k["duration_us"] for k in kernels[first:last + 1]))
    runs = collective_runs(kernels)
    layers, own_first_index = [], 0
    for (_, gather_first, gather_last), (_, combine_first, combine_last) in zip(runs[0::2], runs[1::2]):
        gather_start_us = kernels[gather_first]["start_us"]
        own_us = (busy_us(kernels[:gather_first], gather_start_us) if not layers
                  else gather_start_us - kernels[own_first_index]["start_us"])
        moe_phase = kernels[gather_last + 1:combine_first]
        router, own_router = router_interval(moe_phase), router_interval(kernels[own_first_index:gather_first])
        experts_start_us = next((kernel["start_us"] for kernel in moe_phase if EXPERT_KERNEL.search(kernel["name"])),
                                None)
        combine = span(combine_first, combine_last)
        layers.append({"own_us": own_us, GATHER: span(gather_first, gather_last), COMBINE: combine,
                       "router_us": router[1] - router[0] if router else None,
                       "experts_us": None if experts_start_us is None else combine[0] - experts_start_us,
                       "own_router_us": own_router[1] - own_router[0] if own_router else 0.0,
                       "simulated_routing_us": sum(kernel["duration_us"] for kernel in moe_phase
                                                   if SIMULATED_ROUTING_KERNEL.search(kernel["name"]))})
        own_first_index = combine_last + 1
    group_ms, in_moe_phase = defaultdict(float), False
    for kernel in kernels:
        in_moe_phase = {GATHER: True, COMBINE: False}.get(kernel["group"], in_moe_phase)
        group = kernel["group"] or ("moe_compute" if in_moe_phase else "attention_projections")
        group_ms[group] += kernel["duration_us"] / US_PER_MS
    return layers, dict(group_ms)


def prefill_attention(kernels: list[dict]) -> dict:
    """One rank's FlashInfer batch prefill kernels in one forward, per kind of PREFILL_ATTENTION_KERNELS
    that ran: ms (summed over the layers), grid and blocks_per_sm. Fails if a kind's launches differ in
    grid, as they cannot within a forward (one plan for every layer)."""
    by_kind = {}
    for kind, prefix in PREFILL_ATTENTION_KERNELS.items():
        launches = [kernel for kernel in kernels if prefix in kernel["name"]]
        if launches:
            assert len({str(kernel["grid"]) for kernel in launches}) == 1, f"{kind} launches of several grids"
            by_kind[kind] = {"ms": sum(kernel["duration_us"] for kernel in launches) / US_PER_MS,
                             "grid": launches[0]["grid"], "blocks_per_sm": launches[0]["blocks_per_sm"]}
    return by_kind


def layers_sum_ms(layers: list[dict], key: str) -> float | None:
    """A per-layer time in us summed over the layers, in ms; None if a layer has none."""
    values = [layer[key] for layer in layers]
    return None if None in values else sum(values) / US_PER_MS


def iteration_costs(kernels_by_rank: dict[int, list[dict]]) -> dict:
    """The costs of one forward (module docstring) from each rank's kernels (split_iterations'): its
    transfer_ms, moe_ms and layer_barrier_ms, and ranks, in rank order, with worker_cost_ms,
    transfer_ms, moe_ms, router_ms, experts_ms, simulated_routing_ms, pre_barrier_router_ms,
    gather_wait_ms, combine_wait_ms, kernel_group_ms and prefill_attention. Fails if the ranks ran
    different numbers of layers."""
    layers_by_rank, group_ms_by_rank = zip(*(rank_layers(kernels_by_rank[rank]) for rank in sorted(kernels_by_rank)))
    assert len({len(layers) for layers in layers_by_rank}) == 1, "the ranks ran different numbers of layers"
    rank_costs = [{"worker_cost_ms": sum(layer["own_us"] for layer in layers) / US_PER_MS,
                   "moe_ms": sum(layer[COMBINE][0] - layer[GATHER][1] for layer in layers) / US_PER_MS,
                   "router_ms": layers_sum_ms(layers, "router_us"), "experts_ms": layers_sum_ms(layers, "experts_us"),
                   "simulated_routing_ms": layers_sum_ms(layers, "simulated_routing_us"),
                   "pre_barrier_router_ms": layers_sum_ms(layers, "own_router_us"),
                   "transfer_ms": 0.0, "gather_wait_ms": 0.0, "combine_wait_ms": 0.0, "kernel_group_ms": group_ms,
                   "prefill_attention": prefill_attention(kernels_by_rank[rank])}
                  for rank, layers, group_ms in zip(sorted(kernels_by_rank), layers_by_rank, group_ms_by_rank)]
    for same_layer in zip(*layers_by_rank):   # one layer, every rank
        for collective, wait_key in ((GATHER, "gather_wait_ms"), (COMBINE, "combine_wait_ms")):
            latest_start_us = max(layer[collective][0] for layer in same_layer)
            for cost, layer in zip(rank_costs, same_layer):
                cost[wait_key] += (latest_start_us - layer[collective][0]) / US_PER_MS
                cost["transfer_ms"] += (layer[collective][1] - latest_start_us) / US_PER_MS
    slowest_layers_ms = sum(max(layer["own_us"] for layer in same_layer)
                            for same_layer in zip(*layers_by_rank)) / US_PER_MS
    return {"transfer_ms": statistics.fmean(cost["transfer_ms"] for cost in rank_costs),
            "moe_ms": statistics.fmean(cost["moe_ms"] for cost in rank_costs),
            "layer_barrier_ms": slowest_layers_ms - max(cost["worker_cost_ms"] for cost in rank_costs),
            "ranks": rank_costs}


def reduce_traces(profile_windows: list[dict], kernel_classes_path: Path, moe_layers: int, output_path: Path,
                  delete_traces: bool) -> None:
    """Append one row per traced forward to output_path (JSONL): forward_ct, profile_id and
    iteration_costs'.

    profile_windows: profile_window records (client/inject.py: trace_dir, profile_id, first_forward_ct
        and last_forward_ct), one trace per rank in each trace_dir.
    kernel_classes_path: configs/kernel_classes.yaml. moe_layers: engine.yaml's.
    delete_traces: delete each window's traces once reduced, as the replay's continuous tracing needs
        (~0.15 MB per forward and rank, PLAN §7.4); the cells keep theirs for PF6 and PF8.
    """
    kernel_classes = load_kernel_classes(kernel_classes_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for window in profile_windows:
        forward_cts = list(range(window["first_forward_ct"], window["last_forward_ct"] + 1))
        trace_paths = window_trace_paths(Path(window["trace_dir"]))
        split = {rank: split_iterations(read_gpu_kernels(path), forward_cts, kernel_classes, moe_layers)
                 for rank, path in trace_paths.items()}
        with output_path.open("a") as output_file:
            for forward_ct in forward_cts:
                costs = iteration_costs({rank: split[rank][forward_ct] for rank in split})
                output_file.write(json.dumps({"forward_ct": forward_ct, "profile_id": window["profile_id"],
                                              **costs}) + "\n")
        if delete_traces:
            for path in trace_paths.values():
                path.unlink()


def read_trace_costs(path: Path) -> dict[int, dict]:
    """reduce_traces' rows by forward_ct."""
    return {row["forward_ct"]: row for row in map(json.loads, path.read_text().splitlines())}
