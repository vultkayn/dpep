"""The prefill server's log under disaggregation (agentic_prefill/e4): when each request reached it and when it left
each of its stages, the tokens its cache held and the bytes it sent. Written by the hooks of AFTER_HOOKS (end of file)
in the scheduler processes; a server that is not a prefill server writes nothing. Line numbers are SGLang f434170b93's.

A request's life on a prefill server: the bootstrap queue (until its decode server has allocated its KV and said where),
the waiting queue, its prefill forwards, then the transfer queue until the decode server has its KV
(disaggregation/prefill.py). SGLang stamps each step in req.time_stats (observability/req_time_stats.py
SchedulerReqTimeStats) with time.perf_counter, on Linux the clock of time.monotonic_ns, the step log's and the
client's; a stamp not reached is 0 there and None here.

Log: <IVSG_LOG_DIR>/pd_log/rank<attention-DP rank>.jsonl (ivsg.rank_log), records:
- hooks: the targets below, written first;
- arrival: rid, time_ns, prompt_tokens, as the request enters the bootstrap queue;
- done: rid, status (sent, or aborted); received_ns, bootstrap_entry_ns, bootstrap_done_ns, wait_entry_ns,
  forward_entry_ns, prefill_finished_ns, transfer_entry_ns, transfer_finished_ns; prompt_tokens; cached_tokens, its
  cache hit at admission; decode_prefix_tokens, what the decode server held already and was not sent;
  transfer_mb_rank (MiB) and transfer_gb_s_rank (GiB/s), this attention-TP rank's share of the bytes and their
  rate from the first chunk queued to the last one received, which spans the forward when SGLang sends the cached
  prefix ahead of it; attn_tp_size, the number of such shares.
A request that ends another way (aborted in the bootstrap or the waiting queue) has an arrival and no done record.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from sglang.srt.runtime_context import get_parallel

from ivsg.rank_log import write_rank_log_record

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.scheduler import Scheduler

STAGE_STAMPS = {   # the done record's field → SchedulerReqTimeStats' attribute
    "received_ns": "scheduler_recv_time",
    "bootstrap_entry_ns": "prefill_bootstrap_queue_entry_time",
    "bootstrap_done_ns": "bootstrap_done_time",
    "wait_entry_ns": "wait_queue_entry_time",
    "forward_entry_ns": "forward_entry_time",
    "prefill_finished_ns": "prefill_finished_time",
    "transfer_entry_ns": "prefill_transfer_queue_entry_time",
    "transfer_finished_ns": "prefill_kv_transfer_finish_time",
}


def after_add_request_to_queue(return_value: None, scheduler: Scheduler, req: Req, is_retracted: bool = False) -> None:
    """AFTER Scheduler._add_request_to_queue (managers/scheduler.py:4157): the arrival record, on a prefill server
    only. A request put back in the queue (is_retracted) has arrived already."""
    if scheduler.disaggregation_mode.value != "prefill" or is_retracted:
        return
    write_rank_log_record("pd_log", HOOK_TARGETS, {"record": "arrival", "rid": req.rid, "time_ns": time.monotonic_ns(),
                                                   "prompt_tokens": len(req.origin_input_ids)})


def after_process_transfer_queue(done_reqs: list[Req], scheduler: Scheduler) -> None:
    """AFTER SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue (disaggregation/prefill.py:1505),
    called once per pass on a prefill server, which returns the requests whose transfer ended in it, their stamps and
    transfer metrics set: one done record each."""
    for req in done_reqs or ():
        stats = req.time_stats
        stamps = {field: round(value * 1e9) if (value := getattr(stats, name)) > 0 else None
                  for field, name in STAGE_STAMPS.items()}
        aborted = type(req.finished_reason).__name__ == "FINISH_ABORT"
        write_rank_log_record("pd_log", HOOK_TARGETS, {
            "record": "done", "rid": req.rid, "status": "aborted" if aborted else "sent", **stamps,
            "prompt_tokens": len(req.origin_input_ids), "cached_tokens": req.cached_tokens,
            "decode_prefix_tokens": req.disagg_decode_prefix_len, "transfer_mb_rank": stats.transfer_total_mb,
            "transfer_gb_s_rank": stats.transfer_speed_gb_s, "attn_tp_size": get_parallel().attn_tp_size})


AFTER_HOOKS = {
    "sglang.srt.managers.scheduler.Scheduler._add_request_to_queue": after_add_request_to_queue,
    "sglang.srt.disaggregation.prefill.SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue":
        after_process_transfer_queue,
}
HOOK_TARGETS = list(AFTER_HOOKS)
