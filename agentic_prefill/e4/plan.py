"""E4's plan (e4.yaml): a campaign's clusters and runs, in the order run.py runs them, and a time estimate. CPU only, no
SGLang; from the repository root:
    python3 -m agentic_prefill.e4.plan <campaign> [--config agentic_prefill/e4/e4.yaml] [--pilot <pilot.json>]

A cluster (e3's "engine") is one start of a layout's servers: its prefill servers, then its decode servers, each on the
next GPUs of the node (--base-gpu-id: every process sees all 8, which Mooncake's NVLink transport needs to open a peer
GPU's memory), each with its own port. Its name is the layout's, plus -dcache if the decode servers keep a prefix cache.

A session is pinned to one prefill server and one decode replica (pair): session i goes to prefill server i mod n_P and
decode replica (i div n_P) mod n_D, so every (prefill, decode) pair is used. Only its prefill server holds its context.

A run is one load λ, one seed and one replay mode:
- closed: E3's, a turn issued once the previous one's last token has arrived, plus its tool time;
- open: the same sessions at the same arrivals, each turn at its original offset in the trace (recorded_times.py);
- poisson: the single-turn control, made from the closed run of the same λ and seed on the same cluster, which must have
  finished: the same requests in the same order (poisson_requests in run.py), their arrivals redrawn.
Within a cluster the runs go by λ, then seed, then mode (closed before poisson).

A campaign with part_of is some of another's layouts, decode caches, modes and seeds. Its runs are that campaign's, under
the same names in the same results directory (results_name), so whichever of the two runs second skips what is finished.
"""
import argparse
import copy
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml

from agentic_prefill.e3.plan import PILOT_FILE, Plan, lowest_rate, read_pilot  # noqa: F401 (run.py's, from here)

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "e4.yaml"
MODES = ("closed", "open", "poisson")   # the order of a cell's runs
GRID_KEYS = ("layouts", "decode_cache", "modes", "seeds", "loads")
PART_KEYS = ("layouts", "decode_cache", "modes", "seeds")   # what a part_of campaign may restrict
GPUS = 8


@dataclass(frozen=True)
class ServerSpec:
    """One SGLang server of a cluster. Its fields and load_flags() are what e2/run.py engine_configs reads of a spec."""
    name: str                     # <cluster>-P<i> or -D<i>, e.g. 2P2D-P0
    role: str                     # prefill or decode
    index: int                    # among its pool's servers
    attn_dp_size: int
    tp_size: int
    ep_size: int
    base_gpu_id: int
    port: int
    nccl_port: int
    bootstrap_port: int | None    # a prefill server's
    chunk_tokens: int
    transfer_backend: str
    decode_cache: bool

    @property
    def attn_tp_size(self) -> int:
        return self.tp_size // self.attn_dp_size

    @property
    def label(self) -> str:
        return ("P" if self.role == "prefill" else "D") + str(self.index)

    @property
    def server_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def load_flags(self) -> dict:
        flags = {"base_gpu_id": self.base_gpu_id, "nccl_port": self.nccl_port,
                 "chunked_prefill_size": self.attn_dp_size * self.chunk_tokens,
                 "disaggregation_mode": self.role, "disaggregation_transfer_backend": self.transfer_backend}
        if self.attn_dp_size == 1:   # SGLang turns it off without attention DP (arg_groups/overrides.py:1745)
            flags["enable_dp_lm_head"] = False
        if self.bootstrap_port is not None:
            flags["disaggregation_bootstrap_port"] = self.bootstrap_port
        if self.role == "decode" and self.decode_cache:
            flags["disaggregation_decode_enable_radix_cache"] = True
        return flags


@dataclass(frozen=True)
class EngineSpec:
    """One cluster start of a campaign."""
    name: str
    layout: str
    decode_cache: bool
    servers: tuple[ServerSpec, ...]

    @property
    def prefill(self) -> list[ServerSpec]:
        return [server for server in self.servers if server.role == "prefill"]

    @property
    def decode(self) -> list[ServerSpec]:
        return [server for server in self.servers if server.role == "decode"]

    @property
    def decode_replicas(self) -> list[tuple[int, int]]:
        """Each decode replica as (decode server, its attention-DP rank)."""
        return [(server.index, rank) for server in self.decode for rank in range(server.attn_dp_size)]

    @property
    def unequal_tp(self) -> bool:
        return len({server.attn_tp_size for server in self.servers}) > 1

    @property
    def prefill_gpus(self) -> int:
        return sum(server.tp_size for server in self.prefill)

    @property
    def prefill_share(self) -> float:
        """r, the cluster's static prefill share of the GPUs."""
        return self.prefill_gpus / sum(server.tp_size for server in self.servers)

    def pair(self, position: int) -> tuple[int, int, int]:
        """Session position's (prefill server, decode server, decode rank) (module docstring)."""
        n_prefill, replicas = len(self.prefill), self.decode_replicas
        return (position % n_prefill, *replicas[position // n_prefill % len(replicas)])


@dataclass(frozen=True)
class RunSpec:
    name: str                     # L<factor>-s<seed>-<mode>, r<rate>-s<seed>-<mode>
    engine: str
    seed: int
    rate: float | None            # λ, sessions/s; None until resolve_rates (knee_factors)
    load_factor: float | None
    mode: str
    warmup_s: float
    measured_s: float
    drain_s: float

    @property
    def closed_name(self) -> str:
        """The closed run a poisson run is made from."""
        return self.name.removesuffix(self.mode) + "closed"


def read_config(path: Path = DEFAULT_CONFIG) -> dict:
    """e4.yaml, its `workload` that of workload_from, overridden by its own keys."""
    config = yaml.safe_load(path.read_text())
    if source := config.get("workload_from"):
        shared = yaml.safe_load((REPOSITORY / source).read_text())["workload"]
        config["workload"] = {**shared, **(config.get("workload") or {})}
    return config


def results_name(config: dict, campaign: str) -> str:
    """The directory of the campaign's results: its own name, or that of the campaign it is a part of."""
    assert campaign in config["campaigns"], (campaign, "not in", list(config["campaigns"]))
    return config["campaigns"][campaign].get("part_of", campaign)


def campaign_config(config: dict, campaign: str) -> dict:
    """e4.yaml with the campaign's grid under `grid`, its pacing overrides applied and its checks under `checks`."""
    whole_name = results_name(config, campaign)
    resolved = copy.deepcopy(config)
    overrides = copy.deepcopy(config["campaigns"][whole_name])
    if whole_name != campaign:
        part = {key: value for key, value in config["campaigns"][campaign].items() if key != "part_of"}
        assert "part_of" not in overrides, (campaign, whole_name, "is itself a part")
        assert all(key in PART_KEYS and set(values) <= set(overrides[key]) for key, values in part.items()), (
            campaign, part, "is not a part of", whole_name)
        overrides |= copy.deepcopy(part)
    resolved["pacing"].update(overrides.pop("pacing", {}))
    resolved["checks"] = overrides.pop("checks", {})
    assert set(overrides) == set(GRID_KEYS), (campaign, sorted(overrides), "expected", sorted(GRID_KEYS))
    loads, modes = overrides["loads"], overrides["modes"]
    assert sum(key in loads for key in ("rates", "knee_factors", "search")) == 1, (campaign, loads)
    assert "knee_factors" not in loads or loads.get("from") == "pilot", (campaign, loads)
    assert set(modes) <= set(MODES), (campaign, modes)
    assert "poisson" not in modes or "closed" in modes, (campaign, "the poisson control is made from the closed runs")
    assert "search" not in loads or modes == ["closed"], (campaign, "the λ search is the closed loop's")
    resolved["grid"], resolved["campaign"] = overrides, campaign
    return resolved


def engine_specs(config: dict) -> list[EngineSpec]:
    """The campaign's clusters (module docstring)."""
    clusters = []
    for layout in config["grid"]["layouts"]:
        for decode_cache in config["grid"]["decode_cache"]:
            name = layout + ("-dcache" if decode_cache else "")
            servers, base_gpu = [], 0
            for role in ("prefill", "decode"):
                pool = config["layouts"][layout][role]
                for index in range(pool["servers"]):
                    position = len(servers)
                    servers.append(ServerSpec(
                        name=f"{name}-{'P' if role == 'prefill' else 'D'}{index}", role=role, index=index,
                        attn_dp_size=pool["attn_dp_size"], tp_size=pool["tp_size"], ep_size=pool["ep_size"],
                        base_gpu_id=base_gpu, port=config["ports"]["base"] + position * config["ports"]["step"],
                        nccl_port=config["ports"]["nccl_base"] + position * config["ports"]["nccl_step"],
                        bootstrap_port=config["transfer"]["bootstrap_port"] + index if role == "prefill" else None,
                        chunk_tokens=config["engine"]["chunk_tokens"],
                        transfer_backend=config["transfer"]["backend"], decode_cache=decode_cache))
                    base_gpu += pool["tp_size"]
            assert base_gpu == GPUS, (layout, f"uses {base_gpu} GPUs, not {GPUS}")
            assert all(server.attn_dp_size == 1 for server in servers if server.role == "prefill"), (
                layout, "a prefill server has one replica: the sessions are pinned to servers")
            clusters.append(EngineSpec(name, layout, decode_cache, tuple(servers)))
    return clusters


def run_name(rate: float | None, load_factor: float | None, seed: int, mode: str) -> str:
    return (f"L{load_factor:g}" if load_factor is not None else f"r{rate:.4g}") + f"-s{seed}-{mode}"


def make_run(config: dict, spec: EngineSpec, seed: int, rate: float | None, load_factor: float | None,
             mode: str) -> RunSpec:
    pacing = config["pacing"]
    return RunSpec(run_name(rate, load_factor, seed, mode), spec.name, seed, rate, load_factor, mode,
                   pacing["warmup_s"], pacing["measured_s"], pacing["drain_s"])


def plan(config: dict, campaign: str) -> Plan:
    """The campaign's clusters and runs (module docstring); knee_factors runs have rate None until resolve_rates."""
    config = campaign_config(config, campaign)
    grid, loads = config["grid"], config["grid"]["loads"]
    modes = [mode for mode in MODES if mode in grid["modes"]]
    points = [(rate, None) for rate in sorted(loads.get("rates", []))] \
        + [(None, factor) for factor in sorted(loads.get("knee_factors", []))]
    result = Plan(campaign, config, engine_specs(config))
    for spec in result.engines:
        result.runs[spec.name] = [make_run(config, spec, seed, rate, factor, mode)
                                  for rate, factor in points for seed in grid["seeds"] for mode in modes]
    return result


def resolve_rates(result: Plan, pilot: dict) -> None:
    """Set each knee_factors run's λ to its factor x pilot.json's knee. Fails if the pilot found no knee."""
    assert pilot.get("knee_rate") is not None, ("pilot.json has no knee: the pilot's attainment never crossed",
                                                pilot.get("search_outcome"))
    for name, runs in result.runs.items():
        result.runs[name] = [dataclasses.replace(run, rate=run.load_factor * pilot["knee_rate"]) for run in runs]


def runs_left(result: Plan, finished: set[tuple[str, str]]) -> Plan:
    """The plan without its finished (cluster, run)s, nor the clusters they leave without a run."""
    runs = {name: [run for run in runs if (name, run.name) not in finished] for name, runs in result.runs.items()}
    return dataclasses.replace(result, engines=[spec for spec in result.engines if runs[spec.name]], runs=runs)


def estimate_s(result: Plan) -> dict[str, float]:
    """Seconds per cluster: its start, its probes and warm-up, and per run its warm-up, window and overhead; a search
    counts 4 + bisection_steps runs."""
    estimates, pacing = result.config["estimates"], result.config["pacing"]
    run_s = pacing["warmup_s"] + pacing["measured_s"] + estimates["run_overhead_s"]
    runs = 4 + result.loads["search"]["bisection_steps"] if result.is_search else None
    return {spec.name: estimates["engine_start_s"] + pacing["engine_warmup_s"] + 60
            + (runs or len(result.runs[spec.name])) * run_s for spec in result.engines}


def describe(result: Plan, pilot: dict | None = None) -> str:
    """The plan: per cluster its servers and runs, and the estimate."""
    config, loads, pacing, workload = result.config, result.loads, result.config["pacing"], result.config["workload"]
    seconds = estimate_s(result)
    lines = [f"E4 campaign '{result.campaign}': {len(result.engines)} clusters, "
             + (f"a λ search (start {loads['search']['start']}/s)" if result.is_search
                else f"{sum(len(runs) for runs in result.runs.values())} runs"),
             f"workload: E3's TraceLab sessions, warm prefix {workload['warm_prefix_tokens']:,}, P <= "
             f"{workload['max_new_tokens']:,}, K <= {workload['max_cached_tokens']:,}, O <= "
             f"{workload['max_output_tokens']:,}; modes {config['grid']['modes']}; seeds {config['grid']['seeds']}",
             f"pacing: warm-up {pacing['warmup_s']:g} s, measured {pacing['measured_s']:g} s, drain <= "
             f"{pacing['drain_s']:g} s; KV transfer: {config['transfer']['backend']}, "
             + " ".join(f"{k}={v}" for k, v in {**config["transfer"]["server_env"],
                                                **config["transfer"]["process_env"]}.items())]
    if result.from_pilot:
        lines.append(f"loads: {loads['knee_factors']} x the pilot's knee"
                     + (" (pilot.json not found yet)" if pilot is None else f" {pilot['knee_rate']:.4g}/s = "
                        + ", ".join(f"{factor * pilot['knee_rate']:.4g}" for factor in loads["knee_factors"])
                        + " sessions/s"))
    elif "rates" in loads:
        lines.append(f"loads: λ {loads['rates']} sessions/s")
    lines.append("")
    for spec in result.engines:
        lines.append(f"{spec.name}: prefill share of the GPUs {spec.prefill_share:g}, decode prefix cache "
                     f"{'on' if spec.decode_cache else 'off'}"
                     + (", staging buffer (unequal attention TP)" if spec.unequal_tp else "")
                     + f", ~{seconds[spec.name] / 60:.0f} min")
        for server in spec.servers:
            last = server.base_gpu_id + server.tp_size - 1
            lines.append(f"    {server.label}: {server.role}, (d, t, e) = ({server.attn_dp_size}, "
                         f"{server.attn_tp_size}, {server.ep_size}), GPUs {server.base_gpu_id}-{last}, port {server.port}")
        lines.append("    runs: " + (", ".join(
            run.name + ("" if run.rate is None else f" (λ {run.rate:.4g})") for run in result.runs[spec.name])
            or "the λ search's"))
    lines += ["", f"estimate: {sum(seconds.values()) / 3600:.1f} h (e4.yaml estimates; the first start of a layout adds "
                  "its JIT compiles)"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--pilot", type=Path, help="a pilot.json, to resolve a knee_factors campaign's loads")
    parser.add_argument("--results-name", action="store_true", help="print the name of its results directory and exit")
    arguments = parser.parse_args()
    if arguments.results_name:
        print(results_name(read_config(arguments.config), arguments.campaign))
        raise SystemExit(0)
    campaign_plan = plan(read_config(arguments.config), arguments.campaign)
    pilot_data = read_pilot(arguments.pilot) if arguments.pilot else None
    if pilot_data is not None and campaign_plan.from_pilot:
        resolve_rates(campaign_plan, pilot_data)
    print(describe(campaign_plan, pilot_data))
