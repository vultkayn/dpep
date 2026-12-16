"""The open loop's timestamps (e4.yaml modes' open): how long each model call of TraceLab took, which E3's sessions
file does not hold. A turn's original issue time follows from them: send_{j+1} = send_j + call_j + idle_j, call_j the
time from turn j's send to its last output event and idle_j the sessions file's idle_after_s (the tool time after it).

Built once, on the dev box, from TraceLab's JSONL with thunderagent-replay's reader (tracelab_survey.py load and
send_times, which sessions_from_tracelab.py computed idle_after_s with), one value per turn of the sessions file, in its
order; the file is in the repository, so the node needs neither:
    PYTHONPATH=~/thunderagent-replay python3 -m agentic_prefill.e4.recorded_times ~/tracelab/v0.0.2/syfi_coding_trace.jsonl.gz
Format call_times/1, gzipped JSON: sessions_sha256 (the sessions file it goes with), dataset_sha256, call_s (seconds; null
where the trace has no output event for the call or its clock ran backwards).
"""
import argparse
import gzip
import hashlib
import json
import statistics
from pathlib import Path

from agentic_prefill.e3 import sessions as e3_sessions

FORMAT = "call_times/1"


def call_times(trace_path: Path, rows: list[int]) -> list[float | None]:
    """Each row's call duration in seconds; rows: 0-based rows of TraceLab's JSONL."""
    import tracelab_survey
    sessions, _ = tracelab_survey.load(trace_path)
    by_row = {}
    for rounds in sessions.values():
        sends, _, _ = tracelab_survey.send_times(rounds)
        for call, send in zip(rounds, sends):
            by_row[call.line] = None if send is None or call.e is None or call.e < send else round(call.e - send, 3)
    return [by_row.get(row) for row in rows]


def build(trace_path: Path, workload: dict, output: Path) -> None:
    content = e3_sessions.read_sessions_file(workload)
    digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    assert digest == content["dataset"]["sha256"], (trace_path, digest, "is not the sessions file's dataset")
    data = {"format": FORMAT, "sessions_sha256": workload["sessions_sha256"], "dataset_sha256": digest,
            "call_s": call_times(trace_path, content["turns"]["src_row"])}
    output.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))


def load(path: Path, workload: dict) -> dict[int, float | None]:
    """{TraceLab row: call seconds} for the sessions file of workload. Fails if path goes with another one."""
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert data["format"] == FORMAT, data["format"]
    assert data["sessions_sha256"] == workload["sessions_sha256"], (path, "goes with another sessions file")
    rows = e3_sessions.read_sessions_file(workload)["turns"]["src_row"]
    assert len(rows) == len(data["call_s"]), (path, len(data["call_s"]), "calls, not", len(rows))
    return dict(zip(rows, data["call_s"]))


def issue_offsets_s(session, call_s: dict[int, float | None], max_call_s: float, unknown_call_s: float) -> list[float]:
    """Each turn's original issue time after its session's first (module docstring): an unknown call counts
    unknown_call_s, and none more than max_call_s. Tool times are the replay's (capped like the closed loop's)."""
    offsets = [0.0]
    for turn in session.turns[:-1]:
        known = call_s.get(turn.src_row)
        call = min(unknown_call_s if known is None else known, max_call_s)
        offsets.append(offsets[-1] + call + turn.idle_s)
    return offsets


if __name__ == "__main__":
    from agentic_prefill.e4 import plan as e4_plan
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace", type=Path)
    arguments = parser.parse_args()
    config = e4_plan.read_config()
    path = e4_plan.REPOSITORY / config["open_loop"]["call_times_file"]
    build(arguments.trace, config["workload"], path)
    known = sorted(value for value in load(path, config["workload"]).values() if value is not None)
    print(f"{path}: {len(known):,} calls, median {statistics.median(known):.2f} s, p90 {known[int(0.9 * len(known))]:.1f} s, "
          f"{sum(value > config['open_loop']['max_call_s'] for value in known)} over max_call_s; "
          f"{path.stat().st_size / 1e3:.0f} kB")
