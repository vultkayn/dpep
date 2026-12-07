"""The plugins' logs (PLAN §5, §7.1, §7.4), under IVSG_LOG_DIR, set per engine load by client/engine.py:
one JSONL file per log and attention-DP rank in the scheduler processes,
<IVSG_LOG_DIR>/<log name>/rank<r>.jsonl, and one per log in the DP controller,
<IVSG_LOG_DIR>/<log name>.jsonl. Each object has a `record` key. The first is a hooks record, the targets
of the module that writes the log: SGLang only logs a hook that fails to apply (v0.5.22
plugins/hook_registry.py:162-166), so PF5 checks that every process wrote it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TextIO

from sglang.srt.runtime_context import get_parallel

_log_files: dict[str, TextIO] = {}  # log name → this process's file, opened by its first record
_writes_rank_logs: bool | None = None   # whether this scheduler is its attention-TP group's first, at the first record


def open_log(log_name: str, relative_path: str, hooks_record: dict) -> TextIO:
    """Open <IVSG_LOG_DIR>/<relative_path> for appending as this process's log log_name, creating its
    directory, and write hooks_record first."""
    path = Path(os.environ["IVSG_LOG_DIR"]) / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    log_file = _log_files[log_name] = path.open("a")
    log_file.write(json.dumps(hooks_record) + "\n")
    return log_file


def append_record(log_file: TextIO, record: dict) -> None:
    """Append record as one JSON line, flushed at once so that the client can follow the log live."""
    log_file.write(json.dumps(record) + "\n")
    log_file.flush()


def write_rank_log_record(log_name: str, hook_targets: list[str], record: dict) -> None:
    """Append record to this scheduler's log log_name. The first call opens
    <IVSG_LOG_DIR>/<log_name>/rank<r>.jsonl (r: the attention-DP rank) with the hooks record
    {rank, targets: hook_targets}. Only the first scheduler of each attention-TP group writes: at
    attention TP t > 1 its t schedulers run the same batches in lockstep (v0.5.22 runtime_context.py:82-90),
    so the others' records would repeat its own, t times in one file. Their hooks still run."""
    global _writes_rank_logs
    if _writes_rank_logs is None:
        _writes_rank_logs = get_parallel().attn_tp_rank == 0
    if not _writes_rank_logs:
        return
    log_file = _log_files.get(log_name)
    if log_file is None:
        rank = get_parallel().attn_dp_rank
        log_file = open_log(log_name, f"{log_name}/rank{rank}.jsonl",
                            {"record": "hooks", "rank": rank, "targets": hook_targets})
    append_record(log_file, record)


def write_controller_log_record(log_name: str, hook_targets: list[str], record: dict) -> None:
    """Append record to the DP controller's log log_name, which is not a rank's. The first call opens
    <IVSG_LOG_DIR>/<log_name>.jsonl with the hooks record {targets: hook_targets}."""
    log_file = _log_files.get(log_name) or open_log(log_name, f"{log_name}.jsonl",
                                                    {"record": "hooks", "targets": hook_targets})
    append_record(log_file, record)
