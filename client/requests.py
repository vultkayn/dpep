"""The replay's request list (PLAN §6.3) and what the client sends for each request.

The list is drawn by thunderagent-replay's own RequestGenerator, so the simulator regenerates the
identical list from the arguments of simulator_workload_args. Token ids are random and distinct per
request (D10); the cached prefix travels as a mock prefix in the request's kv_hints (PLAN §5).

thunderagent-replay's checkout must be on PYTHONPATH for the functions that draw or describe the list
(generate_request_list, draw_request_list, simulator_checkout_commit), which import its `simulator`; the
request bodies need only this repository (agentic_prefill/e2 runs without the simulator).
"""
import json
import math
import random
import subprocess
from pathlib import Path

from typing import TYPE_CHECKING

import numpy

from ivsg import (ADMISSION_GATE_ACTION_TYPE, ADMISSION_GATE_ACTION_VERSION, FORWARD_GATE_ACTION_TYPE,
                  FORWARD_GATE_ACTION_VERSION, MOCK_PREFIX_ACTION_TYPE, MOCK_PREFIX_ACTION_VERSION)

if TYPE_CHECKING:
    import simulator

# The kv_hints envelope (SGLang v0.5.22 managers/kv_hints.py:16-40). The protocol version is the one
# of SGLang's own test (test/registered/unit/managers/test_io_struct.py:1171); the action's type and
# version are ivsg's, which reads them.
KV_HINTS_PROTOCOL_VERSION = "0.1"

# The workload keys that are RequestGenerator's length distributions, in its argument order.
DISTRIBUTION_KEYS = ("prefill_dist", "decode_dist", "prefix_dist")


def generate_request_list(workload: dict, n_requests: int, rate_per_ms: float,
                          seed: int) -> list[dict]:
    """Draw the replay's requests with thunderagent-replay's RequestGenerator, as simulator.setup does.

    workload: replay.yaml's `workload` (distribution strings in tokens; decode_estimate is not used
        here, it only changes what the simulator assumes).
    n_requests: requests to draw.
    rate_per_ms: Poisson arrival rate, requests per ms (the simulator's time unit).
    seed: the simulator's --seed.
    Returns one dict per request, in arrival order, with the simulator's Request names:
    arrival_time (ms), prefix, n_prefill, n_decode (tokens).
    """
    import simulator

    distributions = [simulator.dist(workload[key]) for key in DISTRIBUTION_KEYS]
    return draw_request_list(
        simulator.RequestGenerator(n_requests, rate_per_ms, *distributions, random.Random(seed)))


def draw_request_list(generator: "simulator.RequestGenerator") -> list[dict]:
    """Every request the generator has left, as generate_request_list returns them. Consumes the
    generator. Each arrival is pulled at its own time: pull(math.inf) never returns, since an
    exhausted generator's next arrival is math.inf (simulator.py RequestGenerator.pull)."""
    drawn = []
    while generator.next_arrival < math.inf:
        drawn += generator.pull(generator.next_arrival)
    return [{"arrival_time": r.arrival_time, "prefix": r.prefix, "n_prefill": r.n_prefill,
             "n_decode": r.n_decode} for r in drawn]


def simulator_workload_args(workload: dict, n_requests: int, rate_per_ms: float,
                            seed: int) -> list[str]:
    """The simulator arguments that regenerate exactly generate_request_list's list for the same
    parameters (see there), plus --decode-estimate. Each workload key is a simulator option name.
    rate_per_ms may be a numpy float (analysis/ceiling.py's), whose repr argparse cannot read."""
    args = ["--requests", str(n_requests), "--rate", repr(float(rate_per_ms)), "--seed", str(seed)]
    for key, value in workload.items():
        args += ["--" + key.replace("_", "-"), str(value)]
    return args


def simulator_checkout_commit() -> str:
    """The commit of the imported thunderagent-replay checkout, suffixed -dirty if it has
    uncommitted changes."""
    import simulator

    checkout = Path(simulator.__file__).parent
    return subprocess.run(["git", "-C", str(checkout), "describe", "--always", "--abbrev=40", "--dirty"],
                          capture_output=True, text=True, check=True).stdout.strip()


def write_request_list(path: Path, requests: list[dict], simulator_args: list[str],
                       simulator_commit: str) -> None:
    """Write the list as JSONL: a provenance header line (the simulator arguments that regenerate
    the list and the simulator commit), then one request per line. Creates the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"simulator_args": simulator_args, "simulator_commit": simulator_commit}
    path.write_text("".join(json.dumps(line) + "\n" for line in [header, *requests]))


def read_request_list(path: Path) -> tuple[list[dict], dict]:
    """The requests of a file written by write_request_list, and its provenance header."""
    header, *requests = (json.loads(line) for line in path.read_text().splitlines())
    return requests, header


def random_token_ids(request_index: int, n_tokens: int, token_id_range: tuple[int, int],
                     seed: int) -> list[int]:
    """The request's input ids (mock prefix, then new tokens): random ids drawn from
    token_id_range (half-open), deterministic in (seed, request_index). The first two ids encode the
    request index, the first one its remainder, so no two requests of one engine load share a
    radix-tree prefix (D10), not even a single token below range-size indices.

    request_index: unique among the requests sent to one engine load between cache flushes.
    n_tokens: prefix plus new tokens, at least 2.
    """
    low, high = token_id_range
    span = high - low
    assert n_tokens >= 2 and 0 <= request_index < span * span, (request_index, n_tokens)
    token_ids = numpy.random.default_rng((seed, request_index)).integers(low, high, n_tokens)
    token_ids[:2] = low + request_index % span, low + request_index // span
    return token_ids.tolist()


def request_id(run_name: str, request_index: int) -> str:
    """The request's rid. Fixed width, because SGLang aborts every request whose rid starts with
    the aborted one (v0.5.22 scheduler.py:5458-5470), so no rid may prefix another."""
    assert 0 <= request_index < 10 ** 8, request_index
    return f"{run_name}-{request_index:08d}"


def request_kv_hints(rid: str, prefix_tokens: int, gate_id: str | None,
                     release_forward_ct: int | None = None) -> dict:
    """The kv_hints envelope of a request: it asks ivsg.mock_prefix for a prefix of prefix_tokens tokens
    (the first prefix_tokens input ids get KV slots and a radix-tree entry at admission, without
    compute), then, if gate_id is not None, ivsg.admission_gate to hold it until gate_id's release, and, if
    release_forward_ct is not None, ivsg.forward_gate to hold it until its rank builds that forward."""
    actions = [{"action_id": MOCK_PREFIX_ACTION_TYPE, "action_type": MOCK_PREFIX_ACTION_TYPE,
                "action_version": MOCK_PREFIX_ACTION_VERSION, "payload": {"prefix_tokens": prefix_tokens}}]
    if gate_id is not None:
        actions.append({"action_id": ADMISSION_GATE_ACTION_TYPE, "action_type": ADMISSION_GATE_ACTION_TYPE,
                        "action_version": ADMISSION_GATE_ACTION_VERSION, "payload": {"gate_id": gate_id}})
    if release_forward_ct is not None:
        actions.append({"action_id": FORWARD_GATE_ACTION_TYPE, "action_type": FORWARD_GATE_ACTION_TYPE,
                        "action_version": FORWARD_GATE_ACTION_VERSION,
                        "payload": {"release_forward_ct": release_forward_ct}})
    return {"protocol_version": KV_HINTS_PROTOCOL_VERSION, "message_id": rid, "actions": actions}


def generate_request_body(rid: str, token_ids: list[int], prefix_tokens: int, max_new_tokens: int,
                          stream: bool, routed_dp_rank: int | None, gate_id: str | None = None,
                          release_forward_ct: int | None = None) -> bytes:
    """The JSON body of one /generate request (v0.5.22 managers/io_struct.py GenerateReqInput).

    rid: request_id's.
    token_ids: the input ids, random_token_ids'.
    prefix_tokens: H, how many of the first input ids are a mock prefix (request_kv_hints); 0 for none.
    max_new_tokens: output tokens, generated past any end-of-sequence token; the first one comes out of
        the last prefill chunk, as the simulator's n_decode counts it (simulator.py Request.advance).
    stream: send each output token as it comes, as a server-sent event.
    routed_dp_rank: the attention-DP rank the request is pinned to; None lets the load balancer pick.
    gate_id: the admission gate that holds the request until its release (ivsg.admission_gate); None for none.
    release_forward_ct: the forward before which its rank holds it (ivsg.forward_gate); None for none.
    Sampling is greedy: temperature 0 means top-k 1 in SGLang.
    """
    return json.dumps({"rid": rid, "input_ids": token_ids, "stream": stream, "routed_dp_rank": routed_dp_rank,
                       "sampling_params": {"max_new_tokens": max_new_tokens, "ignore_eos": True, "temperature": 0},
                       "kv_hints": request_kv_hints(rid, prefix_tokens, gate_id, release_forward_ct)}).encode()


def measured_request_indices(n_requests: int, warmup_fraction: float, cooldown_fraction: float) -> range:
    """The measured requests of a list of n_requests, as indices in arrival order: all but the first
    warmup_fraction and the last cooldown_fraction, by count, and at least one, by the rule of the
    simulator's System.metrics (simulator.py)."""
    first = int(warmup_fraction * n_requests)
    return range(first, max(first + 1, n_requests - int(cooldown_fraction * n_requests)))
