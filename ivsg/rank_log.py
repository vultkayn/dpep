"""The plugins' logs in the scheduler processes (PLAN §5, §7.1): one JSONL file per log and
attention-DP rank, <IVSG_LOG_DIR>/<log name>/rank<r>.jsonl, IVSG_LOG_DIR being set per engine load
by client/engine.py. Each object has a `record` key. The first is a hooks record, the targets of
the module that writes the log: SGLang only logs a hook that fails to apply (v0.5.22
plugins/hook_registry.py:162-166), so PF5 checks that every rank wrote it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TextIO

from sglang.srt.runtime_context import get_parallel

_log_files: dict[str, TextIO] = {}  # log name → this process's file, opened by its first record


def write_rank_log_record(log_name: str, hook_targets: list[str], record: dict) -> None:
    """Append record as one JSON line to this rank's log log_name, flushed at once so that the
    client can follow the log live. The first call for log_name opens
    <IVSG_LOG_DIR>/<log_name>/rank<r>.jsonl (r: the attention-DP rank) and writes the hooks record,
    {rank, targets: hook_targets}, before record."""
    log_file = _log_files.get(log_name)
    if log_file is None:
        rank = get_parallel().attn_dp_rank
        path = Path(os.environ["IVSG_LOG_DIR"]) / log_name / f"rank{rank}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        log_file = _log_files[log_name] = path.open("a")
        log_file.write(json.dumps({"record": "hooks", "rank": rank, "targets": hook_targets}) + "\n")
    log_file.write(json.dumps(record) + "\n")
    log_file.flush()
