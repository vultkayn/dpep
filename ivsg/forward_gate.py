"""Forward gates (agentic_prefill/e2, the controlled misalignment of the protocol's E2): a request is held in
its rank's waiting queue until the scheduler builds a chosen forward, so that the client places a prefill on
a chosen iteration of a chosen rank. DP attention runs the ranks' forwards in lockstep and numbers them alike
(every rank runs every forward, IDLE if it has nothing), so requests gated on the same forward are admitted
in the same forward on every rank, which ivsg.admission_gate's release files cannot promise: a release that
falls between two ranks' walks of their waiting queues straddles two forwards (configs/cells.yaml
injection_attempts).

A request whose kv_hints carry the action "forward_gate" (payload release_forward_ct, F) is held while the
batch its rank is building will run before forward F. A scheduling pass (get_next_batch_to_run, which walks
the waiting queue through PrefillAdder.add_one_req) runs after the previous forward's run_batch in both
event loops, so the batch it builds is launched as forward last_launched_forward_ct + 1; ivsg.steplog's
run_batch hook calls note_launch with each forward's number (the step log's forward_ct). A request that
reaches its rank after its forward's pass is let through at its first pass, late: the client sends each
request ahead of its forward and the analysis reads the forward that ran its chunk from the step log.

Log: <IVSG_LOG_DIR>/forward_gate/rank<attention-DP rank>.jsonl (ivsg.rank_log), records:
- hooks: the target below, whose hook (ivsg.mock_prefix.around_add_one_req) calls is_held, written first;
- held: rid, release_forward_ct, building_forward_ct and time_ns (host monotonic clock, shared by the ranks)
  at the request's first hold;
- passed: rid, release_forward_ct, building_forward_ct (the forward the request may first join: above
  release_forward_ct if it arrived late), held_since_forward_ct (None if it was never held), time_ns.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ivsg import FORWARD_GATE_ACTION_TYPE, FORWARD_GATE_ACTION_VERSION
from ivsg.rank_log import write_rank_log_record

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

HOOK_TARGET = "sglang.srt.managers.schedule_policy.PrefillAdder.add_one_req"
_last_launched_forward_ct = 0          # the latest forward this rank launched (ivsg.steplog.around_run_batch)
_held_since: dict[str, int] = {}       # rid → the forward being built at its first hold
_passed_rids: set[str] = set()         # requests let through: a pass that turns one away asks again


def note_launch(forward_ct: int) -> None:
    """Record that this rank launched forward forward_ct (called by ivsg.steplog's run_batch hook)."""
    global _last_launched_forward_ct
    _last_launched_forward_ct = forward_ct


def building_forward_ct() -> int:
    """The forward the scheduling pass in progress builds: the one after the latest launched."""
    return _last_launched_forward_ct + 1


def release_forward_ct(req: Req) -> int | None:
    """The forward the request waits for: the payload release_forward_ct of its kv_hints action
    "forward_gate", None if it has none. Fails on an action version this plugin does not implement."""
    if req.kv_hints is None:
        return None
    for action in req.kv_hints.actions:
        if action.action_type == FORWARD_GATE_ACTION_TYPE:
            assert action.action_version == FORWARD_GATE_ACTION_VERSION, action
            return action.payload["release_forward_ct"]
    return None


def is_held(req: Req) -> bool:
    """Whether req, a waiting request, stays in the waiting queue: it has a forward gate and the pass in
    progress builds an earlier forward. Side effects: a held record at its first hold, a passed record the
    first time it is let through."""
    release = release_forward_ct(req)
    if release is None:
        return False
    building = building_forward_ct()
    if building < release:
        if req.rid not in _held_since:
            _held_since[req.rid] = building
            write_rank_log_record("forward_gate", [HOOK_TARGET], {
                "record": "held", "rid": req.rid, "release_forward_ct": release, "building_forward_ct": building,
                "time_ns": time.monotonic_ns()})
        return True
    if req.rid not in _passed_rids:
        _passed_rids.add(req.rid)
        write_rank_log_record("forward_gate", [HOOK_TARGET], {
            "record": "passed", "rid": req.rid, "release_forward_ct": release, "building_forward_ct": building,
            "held_since_forward_ct": _held_since.pop(req.rid, None), "time_ns": time.monotonic_ns()})
    return False
