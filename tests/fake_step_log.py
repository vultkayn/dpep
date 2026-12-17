"""Step logs as ivsg.steplog writes them on an engine of sarathi-tcp-slo (SGLang's --tcp-slo-cost-model), for the tests of
agentic_prefill/tcp_slo_log.py and of its users. Standard library only."""
import json
import random
from pathlib import Path
from typing import Callable

# A pass: per replica, its chunks [(cached tokens, new tokens), ...] and the cached tokens of each of its decodes.
Batches = list[tuple[list[tuple[int, int]], list[int]]]


def draw_passes(count: int, replicas: int = 4, seed: int = 0, chunk_every: int = 3) -> list[Batches]:
    """Passes of 1 to 40 decodes per replica, one in chunk_every with chunks on some replicas."""
    rng, passes = random.Random(seed), []
    for index in range(count):
        chunked = [index % chunk_every == 0 and (rank == 0 or rng.random() < 0.6) for rank in range(replicas)]
        passes.append([([(rng.randrange(0, 90_000), rng.randrange(128, 4000))] if chunk else [],
                        [rng.randrange(500, 60_000) for _ in range(rng.randrange(1, 40))]) for chunk in chunked])
    return passes


def simple_ms(batches: Batches) -> float:
    """A pass time without SGLang's cost model: 20 ms, and what the slowest replica's tokens take."""
    return 20 + max(sum(new * (0.03 + 1e-6 * cached) for cached, new in chunks) + 0.1 * len(decode_kv)
                    for chunks, decode_kv in batches)


def write_step_log(engine_dir: Path, passes: list[Batches], measured_ms: Callable[[Batches], float] = simple_ms,
                   predicted_ms: Callable[[Batches], float] | None = simple_ms,
                   change: Callable[[int, int, dict], dict | None] = lambda forward, rank, record: record,
                   start_ns: int = 10**12) -> None:
    """engine_dir's plugin_logs/steplog/rank<r>.jsonl: per pass each replica's delayer_decision record (none without
    predicted_ms: another policy's engine) and step record, and its GPU time, 90% of the pass's. Each forward is launched
    under the overlap loop, 1 ms before the result of the one before. change may alter a record (forward, rank, record),
    or drop it (None)."""
    directory = engine_dir / "plugin_logs" / "steplog"
    directory.mkdir(parents=True, exist_ok=True)
    logs = [[{"record": "hooks", "rank": rank, "targets": []}] for rank in range(len(passes[0]))]
    result_ns = start_ns
    for forward, batches in enumerate(passes, start=1):
        launch_ns, result_ns = result_ns - 10**6, result_ns + round(measured_ms(batches) * 1e6)
        any_chunk = any(chunks for chunks, _ in batches)
        for rank, (chunks, decode_kv) in enumerate(batches):
            records = []
            if predicted_ms is not None:
                records.append({"record": "delayer_decision", "time_ns": launch_ns - 10**5, "allow": True,
                                "reason": "ski_rental" if any_chunk else "", "prefillable": "mixed" if any_chunk else "none",
                                "forward_ct": forward, "planned": [list(chunk) for chunk in chunks],
                                "decode_kv": decode_kv, "predicted_ms": predicted_ms(batches), "plan_ms": 0.1,
                                "pass_ms": 0.6})
            records += [{"record": "step", "rank": rank, "forward_ct": forward, "launch_ns": launch_ns,
                         "result_ns": result_ns, "decodes": len(decode_kv),
                         "chunks": [{"rid": f"r{forward}-{rank}-{index}", "prefix_tokens": cached, "chunk_tokens": new}
                                    for index, (cached, new) in enumerate(chunks)]},
                        {"record": "device_time", "forward_ct": forward, "gpu_ms": 0.9 * measured_ms(batches),
                         "category": "extend" if any_chunk else "decode"}]
            logs[rank] += [kept for record in records if (kept := change(forward, rank, record)) is not None]
    for rank, records in enumerate(logs):
        with (directory / f"rank{rank}.jsonl").open("w") as log:
            log.writelines(json.dumps(record) + "\n" for record in records)
