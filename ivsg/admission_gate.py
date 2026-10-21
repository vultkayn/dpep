"""Admission gates (PLAN §6.2): the injections of one attempt are admitted together, in one forward on
every rank, however far apart their bodies reach the ranks. The tokenizer manager passes them on one
after the other, ~10 ms per 33K-id body, against a ~27 ms decode step on the A100 bring-up
(2026-10-21), so cell S's chunks ran in two forwards.

A request whose kv_hints carry the action "admission_gate" (payload gate_id) is held in its rank's
waiting queue while <IVSG_GATE_DIR>/<gate_id> does not exist. Its first hold creates
<IVSG_GATE_DIR>/<gate_id>.<rid>.held; once every request of the gate has one, the client creates the
release file (client/inject.py run_injections), and each rank admits at its next walk of the waiting
queue, which the ranks run in lockstep with their forwards. IVSG_GATE_DIR (configs/engine.yaml
admission_gate_dir) is on a local file system, shared by the client and the engine.

Log: <IVSG_LOG_DIR>/admission_gate/rank<attention-DP rank>.jsonl (ivsg.rank_log), records:
- hooks: the target below, whose hook (ivsg.mock_prefix.around_add_one_req) calls is_held, written first;
- held: rid, gate_id, time_ns of the request's first hold (host monotonic clock, shared by the ranks).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

from ivsg import ADMISSION_GATE_ACTION_TYPE, ADMISSION_GATE_ACTION_VERSION
from ivsg.rank_log import write_rank_log_record

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

HOOK_TARGET = "sglang.srt.managers.schedule_policy.PrefillAdder.add_one_req"
_held_rids: set[str] = set()   # this rank's requests held at least once


def gate_id(req: Req) -> str | None:
    """The gate of the request: the payload gate_id of its kv_hints action "admission_gate", None if it
    has none. Fails on an action version this plugin does not implement."""
    if req.kv_hints is None:
        return None
    for action in req.kv_hints.actions:
        if action.action_type == ADMISSION_GATE_ACTION_TYPE:
            assert action.action_version == ADMISSION_GATE_ACTION_VERSION, action
            return action.payload["gate_id"]
    return None


def is_held(req: Req) -> bool:
    """Whether req, a waiting request, stays in the waiting queue: it has a gate whose release file does
    not exist yet. Side effects, at its first hold: creates its held marker and writes a held record."""
    request_gate_id = gate_id(req)
    if request_gate_id is None:
        return False
    gate_dir = Path(os.environ["IVSG_GATE_DIR"])
    if (gate_dir / request_gate_id).exists():
        return False
    if req.rid not in _held_rids:
        _held_rids.add(req.rid)
        (gate_dir / f"{request_gate_id}.{req.rid}.held").touch()
        write_rank_log_record("admission_gate", [HOOK_TARGET], {"record": "held", "rid": req.rid,
                                                                "gate_id": request_gate_id,
                                                                "time_ns": time.monotonic_ns()})
    return True
