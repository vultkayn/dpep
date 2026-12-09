"""The preflight gates of PLAN §9 that run in Python: PF2's link law, PF3's loaded MoE config and PF4's
readback, PF4's peak memory, PF5's routing and plugins, PF6's kernel census, PF7's tracing overhead and
PF8's clock alignment. Each check returns its failures, empty when it passes; client/run_stages.py
writes them with the step's report and stops on any. PF1 and the measurements of PF2 and PF3 are
pod/hardware_checks.sh's. Line numbers are SGLang v0.5.22's.
"""
import argparse
import csv
import itertools
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path

import numpy

from analysis import traces
from client import engine, inject
from client import requests as client_requests
from client.replay import client_session

GB_PER_S_PER_BYTE_PER_US = 1e-3   # 1 byte/us = 1e6 bytes/s
MIB_PER_GIB = 1024


def check_topology(gpu_names: list[str], topology_matrix: str, platform_config: dict) -> list[str]:
    """PF1: the GPUs against the platform file. gpu_names: nvidia-smi's, one per GPU. topology_matrix:
    `nvidia-smi topo -m`. Fails on another GPU count or SKU, or on links other than the platform's
    interconnect: NVLink (NV<n>) between every two GPUs, or none (PCIe)."""
    failures = [f"{len(gpu_names)} GPUs, not {platform_config['gpu_count']}"] \
        if len(gpu_names) != platform_config["gpu_count"] else []
    failures += [f"GPU {name!r} is not a {platform_config['gpu']}" for name in gpu_names if platform_config["gpu"] not in name]
    gpu_rows = [line.split()[1:1 + len(gpu_names)] for line in topology_matrix.splitlines() if re.match(r"GPU\d", line)]
    links = [link for row in gpu_rows for link in row if link != "X"]
    expected_nvlink = platform_config["interconnect"] == "nvlink"
    if any(link.startswith("NV") != expected_nvlink for link in links):
        failures.append(f"GPU links {sorted(set(links))}, not {platform_config['interconnect']}")
    return failures


def fit_link_law(nccl_tests_output: Path) -> dict:
    """PF2: t = latency_us + bytes / bandwidth for one collective, by least squares on relative error over
    the out-of-place times of one nccl-tests run (its data rows: size in bytes first, time in us sixth).
    Returns latency_us, bandwidth_gb_s and max_relative_error."""
    rows = [line.split() for line in nccl_tests_output.read_text().splitlines()]
    size_bytes, time_us = numpy.array([[float(row[0]), float(row[5])] for row in rows if row and row[0].isdigit()]).T
    (latency_us, us_per_byte), *_ = numpy.linalg.lstsq(numpy.stack([1 / time_us, size_bytes / time_us], 1),
                                                       numpy.ones_like(time_us), rcond=None)
    relative_errors = (latency_us + us_per_byte * size_bytes) / time_us - 1
    return {"latency_us": float(latency_us), "bandwidth_gb_s": float(GB_PER_S_PER_BYTE_PER_US / us_per_byte),
            "max_relative_error": float(abs(relative_errors).max())}


def check_readback(server_info: dict, command: list[str], server_log: str, engine_config: dict,
                   platform_config: dict, pin_kv_pool: bool) -> list[str]:
    """PF3 and PF4: the running engine against the configs.

    server_info: engine.read_server_info's. command: engine.build_server_command's. server_log: the
    server's output so far. engine_config: engine.yaml with the platform's server_flags merged in.
    pin_kv_pool: whether the load runs on the platform's pool.
    Fails on another SGLang version; on a flag of command whose resolved value differs from the one
    passed (the parser's own option names, so no abbreviation), chunked_prefill_size being resolved per
    attention-DP rank; on a number of attention-DP ranks other
    than attn_dp_size; on a rank whose KV pool is not kv_pool_tokens (pinned pool only: raise
    mem_fraction_static in the platform file), whose running-request cap is not its share of
    max_running_requests, or which lacks one of server_env's variables (SGLANG_EXPOSE_OWN_ENV_VARS,
    scheduler_components/internal_state.py:139-141); and on a server log where the fused MoE fell back
    to its default config (fused_moe_triton_config.py:150-175) or never loaded one from the platform's
    moe_config_dir.
    """
    from sglang.srt.server_args import ServerArgs   # SGLang imports on the pod only

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    arguments = command[command.index("sglang.launch_server") + 1:]
    passed = vars(parser.parse_args(arguments))
    passed_dests = sorted({parser._option_string_actions[token].dest for token in arguments if token.startswith("--")})
    flags = engine_config["server_flags"]
    expected = dict(passed)
    if "chunked_prefill_size" in passed_dests:   # resolved per attention-DP rank (arg_groups/parallel_hook.py:309-324)
        expected["chunked_prefill_size"] = passed["chunked_prefill_size"] // flags["attn_dp_size"]
    failures = [f"SGLang {server_info['version']}, not {engine_config['sglang_version']}"] \
        if server_info["version"] != engine_config["sglang_version"] else []
    # A credential reads back redacted (SGLang after v0.5.22: server_args.py SERVER_ARGS_SECRET_FIELD_NAMES).
    redacted = {dest for dest in ("api_key", "admin_api_key") if server_info.get(dest) == "<redacted>"}
    failures += [f"{dest}: passed {passed[dest]!r}, resolved {server_info.get(dest, '<absent>')!r}, "
                 f"not {expected[dest]!r}" for dest in passed_dests
                 if dest not in redacted and server_info.get(dest, "<absent>") != expected[dest]]
    ranks = server_info["internal_states"]
    if len(ranks) != flags["attn_dp_size"]:
        failures.append(f"{len(ranks)} attention-DP ranks, not {flags['attn_dp_size']}")
    for rank, state in enumerate(ranks):
        kv_pool_tokens = state["memory_usage"]["token_capacity"]
        if pin_kv_pool and kv_pool_tokens != platform_config["kv_pool_tokens"]:
            failures.append(f"rank {rank}: KV pool {kv_pool_tokens} tokens, not {platform_config['kv_pool_tokens']}: "
                            "raise mem_fraction_static in the platform file")
        if state["effective_max_running_requests_per_dp"] != flags["max_running_requests"] // flags["attn_dp_size"]:
            failures.append(f"rank {rank}: {state['effective_max_running_requests_per_dp']} running requests at most")
        failures += [f"rank {rank}: {name}={state['env_vars'].get(name)!r}, not {value!r}"
                     for name, value in engine_config["server_env"].items() if state["env_vars"].get(name) != value]
    if "Using default MoE kernel config" in server_log \
            or f"Using MoE kernel config from {platform_config['moe_config_dir']}" not in server_log:
        failures.append(f"the fused MoE did not load a tuned config from {platform_config['moe_config_dir']} (PF3)")
    return failures


def peak_memory_cell(load_name: str, preflight_config: dict, n_ranks: int) -> dict:
    """The load's worst iterations (preflight.yaml peak_memory) as one cell in cells.yaml's notation, for
    inject.run_cells: every rank's decodes, and one injection per rank in the same iteration, once."""
    peak = preflight_config["peak_memory"][load_name]
    return {"name": f"PF4-{load_name}", "load": load_name, "plain_repeats": 1, "profiled_repeats": 0,
            "configs": [{"population": {"all": [peak["decodes_per_rank"], peak["context_tokens"]]},
                         "injections": [[rank, peak["history_tokens"], peak["chunk_tokens"]] for rank in range(n_ranks)]}]}


def read_gpu_memory_mib() -> list[tuple[int, int]]:
    """Each GPU's total and used memory, MiB (nvidia-smi)."""
    output = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True).stdout
    return [tuple(map(int, line.split(","))) for line in output.splitlines()]


def check_peak_memory(gpu_memory_mib: list[tuple[int, int]], preflight_config: dict, platform_config: dict) -> list[str]:
    """PF4: every GPU's free memory once the load's worst iterations have run (peak_memory_cell). The
    caching allocator keeps what they reserved, since the flush that started their cells emptied it
    (engine.flush_cache). gpu_memory_mib: read_gpu_memory_mib's. Fails below min_free_gib_at_peak,
    proposing the pool pool_step_tokens smaller (D6)."""
    free_gib = [(total - used) / MIB_PER_GIB for total, used in gpu_memory_mib]
    if min(free_gib) >= preflight_config["min_free_gib_at_peak"]:
        return []
    return [f"free GiB at the peak {[round(gib, 2) for gib in free_gib]}, under {preflight_config['min_free_gib_at_peak']}:"
            f" set kv_pool_tokens to {platform_config['kv_pool_tokens'] - preflight_config['pool_step_tokens']}"]


async def check_routing_and_plugins(engine_config: dict, cells_config: dict, preflight_config: dict,
                                    run_dir: Path) -> list[str]:
    """PF5 on the idle engine, its radix cache flushed first: one injection pinned to each rank in turn,
    then one request the load balancer places, each a mock prefix of routing_check's history_tokens and
    its chunk_tokens. Fails if an injection ran elsewhere than its rank, if a request did not run as one
    chunk after its mock prefix or reports other cached tokens (meta_info cached_tokens), if a rank's
    step log or mock-prefix log has no hooks record first (ivsg.rank_log), or, with more than one rank,
    if the DP controller's dispatch log does not record the placed request.
    engine_config: as check_readback's. cells_config: cells.yaml (pacing and token ids)."""
    check = preflight_config["routing_check"]
    history_tokens, chunk_tokens = check["history_tokens"], check["chunk_tokens"]
    n_ranks, token_id_range = engine_config["server_flags"]["attn_dp_size"], tuple(engine_config["random_token_id_range"])
    engine.flush_cache(engine_config["server_url"], engine_config["flush_timeout_s"])
    plugin_logs = run_dir / engine.PLUGIN_LOGS_SUBDIR
    follower = inject.StepLogFollower(plugin_logs / "steplog", n_ranks, cells_config["step_log_poll_s"],
                                      cells_config["engine_wait_timeout_s"])
    request_indices, failures, sent = itertools.count(), [], []
    async with client_session(engine_config["server_url"]) as session:
        for rank in range(n_ranks):
            sent += await inject.run_injections(session, follower, "PF5", [[rank, history_tokens, chunk_tokens]],
                                                request_indices, token_id_range, cells_config["token_id_seed"],
                                                Path(engine_config["admission_gate_dir"]), f"PF5-r{rank}")
        request_index = next(request_indices)
        placed_rid = client_requests.request_id("PF5", request_index)
        body = client_requests.generate_request_body(placed_rid, client_requests.random_token_ids(
            request_index, history_tokens + chunk_tokens, token_id_range, cells_config["token_id_seed"]),
            history_tokens, 1, stream=False, routed_dp_rank=None)
        placed_meta_info = (await inject.post_generate(session, body))["meta_info"]
        await follower.wait_until(lambda: placed_rid in follower.chunks, f"chunk of {placed_rid}")
    for rid, rank, meta_info in [*((record["rid"], record["rank"], record["meta_info"]) for record in sent),
                                 (placed_rid, None, placed_meta_info)]:
        chunks = [(chunk["prefix_tokens"], chunk["chunk_tokens"]) for chunk in follower.chunks[rid]]
        if chunks != [(history_tokens, chunk_tokens)] or meta_info["cached_tokens"] != history_tokens:
            failures.append(f"{rid}: chunks {chunks}, cached_tokens {meta_info['cached_tokens']}")
        if rank is not None and follower.chunks[rid][0]["rank"] != rank:
            failures.append(f"{rid}: pinned to rank {rank}, ran on rank {follower.chunks[rid][0]['rank']}")
    for log_name, rank in itertools.product(("steplog", "mock_prefix"), range(n_ranks)):
        log_path = plugin_logs / log_name / f"rank{rank}.jsonl"
        if not log_path.exists() or '"record": "hooks"' not in log_path.read_text().partition("\n")[0]:
            failures.append(f"{log_path}: no hooks record")
    dispatch_path = plugin_logs / "dispatch.jsonl"
    if n_ranks > 1 and (not dispatch_path.exists() or placed_rid not in dispatch_path.read_text()):
        failures.append(f"{dispatch_path}: no pick of {placed_rid}")
    return failures


async def run_census_window(engine_config: dict, cells_config: dict, preflight_config: dict, run_dir: Path) -> dict:
    """PF6 and PF8's profile window, on the idle engine: a trace started at once (its first forward the
    next one), over the configurations of preflight.yaml's census_cells run one after the other
    (inject.run_cells, records in <run_dir>/census.jsonl), stopped once they are done and the engine is
    idle, its last forward the latest logged. Returns its profile_window record."""
    server_url, n_ranks = engine_config["server_url"], engine_config["server_flags"]["attn_dp_size"]
    follower = inject.StepLogFollower(run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog", n_ranks,
                                      cells_config["step_log_poll_s"], cells_config["engine_wait_timeout_s"])
    follower.read_new_rows()
    profile_id = "census"
    window = {"record": "profile_window", "profile_id": profile_id,
              "trace_dir": str(run_dir / engine.TRACES_SUBDIR / profile_id), "num_steps": None,
              "first_forward_ct": follower.latest_forward_ct() + 1}
    engine.start_profile(server_url, Path(window["trace_dir"]), None, None, engine_config["profile_activities"], profile_id)
    await inject.run_cells(engine_config, cells_config, preflight_config["census_cells"], run_dir, run_dir / "census.jsonl")
    engine.stop_profile(server_url)
    follower.read_new_rows()
    return {**window, "last_forward_ct": follower.latest_forward_ct()}


def check_kernel_census(window: dict, kernel_classes_path: Path, preflight_config: dict, census_path: Path) -> list[str]:
    """PF6: every kernel name of the window's traces, written to census_path (CSV: name, group, count,
    gpu_us), its group the first of kernel_classes.yaml that matches, else by_position if it matches
    preflight.yaml's positional_kernel_patterns (the GEMMs, which traces.py classes by their place in the
    layer), else unclassified. Fails beyond max_unclassified_kernels unclassified names."""
    kernel_classes = traces.load_kernel_classes(kernel_classes_path)
    positional = re.compile("|".join(preflight_config["positional_kernel_patterns"]))
    counts, gpu_us = Counter(), Counter()
    for trace_path in traces.window_trace_paths(Path(window["trace_dir"])).values():
        for kernel in traces.read_gpu_kernels(trace_path):
            counts[kernel["name"]] += 1
            gpu_us[kernel["name"]] += kernel["duration_us"]
    groups = {name: traces.kernel_group(name, kernel_classes) or ("by_position" if positional.search(name)
                                                                  else "unclassified") for name in counts}
    with census_path.open("w", newline="") as census_file:
        writer = csv.writer(census_file)
        writer.writerow(["name", "group", "count", "gpu_us"])
        writer.writerows([name, groups[name], counts[name], round(gpu_us[name], 1)] for name in sorted(counts))
    unclassified = sorted(name for name, group in groups.items() if group == "unclassified")
    return [f"{len(unclassified)} unclassified kernels (see {census_path}): {unclassified}"] \
        if len(unclassified) > preflight_config["max_unclassified_kernels"] else []


def check_clock_alignment(window: dict, kernel_classes_path: Path, moe_layers: int, tolerance_us: float) -> list[str]:
    """PF8: the end of each MoE combine, a collective, as each rank's trace times it; the spread over the
    ranks (max - min) per layer and forward of the window. Fails if the median spread exceeds
    tolerance_us: the ranks' clocks disagree, and per-rank waits at the collectives (§7.2) would be off."""
    kernel_classes = traces.load_kernel_classes(kernel_classes_path)
    forward_cts = list(range(window["first_forward_ct"], window["last_forward_ct"] + 1))
    combine_ends: dict[tuple[int, int], list[float]] = {}   # (forward_ct, layer) → each rank's combine end, us
    trace_paths = traces.window_trace_paths(Path(window["trace_dir"]))
    for trace_path in trace_paths.values():
        kernels_by_forward = traces.split_iterations(traces.read_gpu_kernels(trace_path), forward_cts, kernel_classes,
                                                     moe_layers)
        for forward_ct, kernels in kernels_by_forward.items():
            for layer, layer_times in enumerate(traces.rank_layers(kernels)[0]):
                combine_ends.setdefault((forward_ct, layer), []).append(layer_times[traces.COMBINE][1])
    spreads_us = [max(ends) - min(ends) for ends in combine_ends.values() if len(ends) == len(trace_paths)]
    median_spread_us = statistics.median(spreads_us)
    return [f"median spread of the combine ends {median_spread_us:.1f} us, max {max(spreads_us):.1f} us"] \
        if median_spread_us > tolerance_us else []


def check_tracing_overhead(iterations: list[dict], tolerance: float) -> list[str]:
    """PF7: per configuration of the D cell, the median step time of its traced iterations against that
    of its plain ones (neither traced nor next to a window, join.py), relative. iterations:
    analysis/fit.py cell_iterations' of the sarathi load. Fails beyond tolerance (preflight.yaml
    traced_vs_plain_tolerance): the traced decomposition would be biased."""
    failures = []
    d_iterations = sorted((iteration for iteration in iterations if iteration["cell"] == "D"),
                          key=lambda iteration: iteration["config_index"])
    for config_index, config_iterations in itertools.groupby(d_iterations, key=lambda iteration: iteration["config_index"]):
        config_iterations = list(config_iterations)
        traced_ms = statistics.median(iteration["step_ms"] for iteration in config_iterations if iteration["profiled"])
        plain_ms = statistics.median(iteration["step_ms"] for iteration in config_iterations
                                     if not iteration["profiled"] and not iteration["profiler_overhead"])
        if abs(traced_ms / plain_ms - 1) > tolerance:
            failures.append(f"D-c{config_index}: traced {traced_ms:.3f} ms, plain {plain_ms:.3f} ms")
    return failures
