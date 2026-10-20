"""The DP controller's load-balancing picks (PLAN §4, §7.4): each request it routes by total_tokens, with
the loads the pick saw, for the requests' lb_* fields of a real run's trace (analysis/to_sim_trace.py).
Line numbers are SGLang v0.5.22's.

SGLang loads the plugins in the DP controller too, and applies their hooks there (data_parallel_controller.py:882,
plugins/__init__.py:141), before the controller binds total_tokens_scheduler as its dispatch method
(data_parallel_controller.py:174-180), so it calls the hooked one. Each request comes through
dispatching_with_trace, which refreshes the budget from the schedulers' load snapshots, at most every
20 ms (:319-345), then calls total_tokens_scheduler (:840-847). A request pinned by routed_dp_rank goes
to its rank (maybe_external_dp_rank_routing, :787-800); any other goes to DPBudget.dispatch's pick, the
fewest (tokens, requests), which then adds the request's len(input_ids), its whole prompt, and one
request to the winner's counts (:125-140).

Log: <IVSG_LOG_DIR>/dispatch.jsonl (ivsg.rank_log), records:
- hooks: the target below, written first;
- pick: rid, time_ns (host monotonic clock, shared with the schedulers' logs), tokens_per_rank and
  requests_per_rank as the pick saw them, estimated_tokens (what it adds to the winner's tokens), winner.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable

from ivsg.rank_log import write_controller_log_record

if TYPE_CHECKING:
    from sglang.srt.managers.data_parallel_controller import DataParallelController
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput

TOTAL_TOKENS_SCHEDULER_TARGET = ("sglang.srt.managers.data_parallel_controller.DataParallelController"
                                 ".total_tokens_scheduler")


def around_total_tokens_scheduler(total_tokens_scheduler: Callable, controller: DataParallelController,
                                  req: TokenizedGenerateReqInput) -> None:
    """AROUND DataParallelController.total_tokens_scheduler (data_parallel_controller.py:840): route req
    as usual, then, if the load balancer picked its rank, write a pick record; the winner is the rank
    whose request count DPBudget.dispatch raised (:138). A pinned request changes no count and is not
    logged. Parameters and return value are total_tokens_scheduler's; req is the tokenized request the
    controller dispatches (:376, io_struct.py:1063), whose rid is the client's."""
    budget = controller.dp_budget
    time_ns = time.monotonic_ns()
    tokens_per_rank, requests_per_rank = list(budget.total_tokens), list(budget.total_requests)
    total_tokens_scheduler(controller, req)
    winners = [rank for rank, requests in enumerate(budget.total_requests) if requests != requests_per_rank[rank]]
    if not winners:
        return
    (winner,) = winners
    write_controller_log_record("dispatch", [TOTAL_TOKENS_SCHEDULER_TARGET], {
        "record": "pick", "rid": req.rid, "time_ns": time_ns, "tokens_per_rank": tokens_per_rank,
        "requests_per_rank": requests_per_rank, "estimated_tokens": len(req.input_ids), "winner": winner})
