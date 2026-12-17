"""Per-iteration, per-rank step log (PLAN §7.1), written by the hooks of AROUND_HOOKS and
AFTER_HOOKS (end of file) in the scheduler processes. Line numbers are SGLang v0.5.22's. Each hook
takes its target's arguments, after the original function (AROUND) or after the target's return
value, which an AFTER hook keeps by returning None (plugins/hook_registry.py:373-388).

Under the overlap scheduler a batch's result is processed after the next batch has launched
(scheduler.py:2023-2034), so a row opens at launch (run_batch), keyed by forward_ct, and closes at
its result (process_batch_result): batch.forward_iter survives the batch.copy() the latter gets
(scheduler.py:2026, schedule_batch.py:3866). The batch's requests are read at launch, since
scheduling the next batch changes them. Every forward runs exactly one of the three runners'
execute (model_runner.py:1965-2024), whose hook adds the graph and padding modes. The device timer
(SGLANG_ENABLE_METRICS_DEVICE_TIMER=1) times every forward once (decode_cuda_graph_runner.py:1603,
model_runner.py:2014, eager_runner.py:259, 341, 448) and reports the intervals in launch order,
each once its end event has completed (utils/device_timer.py:55-64), usually a forward or two
later: each GPU time goes to the oldest forward still waiting for one, as its own record.

Log: <IVSG_LOG_DIR>/steplog/rank<attention-DP rank>.jsonl (ivsg.rank_log), records:
- hooks: the targets below, written first;
- step: rank, forward_ct; launch_ns at run_batch's start, result_ns once process_batch_result is
  done (host monotonic clock, shared by the ranks); forward_mode as launched (EXTEND, MIXED, DECODE
  or IDLE); local_tokens; tokens_per_rank, SGLang's global_num_tokens (None without DP attention);
  decodes, also those DP attention runs as 1-token extends (dp_attn.py:729-760), and
  decode_kv_tokens, their cached tokens (the simulator's Request.prefix); chunks, one
  {rid, prefix_tokens, chunk_tokens} per request prefilling; graph_mode (decode_graph,
  prefill_graph, eager); padding_mode (MAX_LEN or SUM_LEN, None without DP attention);
  padded_tokens, the token rows this rank's forward ran (its DP padding, then a graph's capture
  bucket); waiting_requests and waiting_tokens, the waiting queue's requests and tokens, and
  kv_tokens_in_use, KV held by requests, without the evictable cache, all three at the row's close:
  under the overlap loop after the next forward's admission and launch (scheduler.py:1992-2034), so
  they describe forward_ct + 1's start. kv_tokens_in_use + waiting_tokens is SGLang's total_tokens
  load (load_inquirer.py:128-133);
- device_time: forward_ct, gpu_ms, category (the timer's label: decode, extend, idle);
- delayer_decision: time_ns, allow, reason (SGLang's output_reason; "" when no rank had a prefill
  ready), prefillable ("all", "mixed" or "none" of the ranks had a prefill ready). One per scheduling pass
  with SGLang's PrefillDelayer, or with the port of ATOM's (ATOM_AFTER_HOOKS; line numbers of
  native.yaml's build), whose reasons are "delay" for a held pass as SGLang's, "interval" for one held to protect
  decode after a prefill-only forward (its decode interval), and for a release what released it: fill, stall, cost, ttft (the tick cap), kv, partial, nodecode, queue_ms, or first (its first
  call always releases). ATOM_AFTER_HOOKS are registered only on a build that has the port (v0.5.22 has not),
  and are not in the hooks record.
  sarathi-tcp-slo (SGLang's --tcp-slo-cost-model; TCP_SLO_AROUND_HOOKS, on a build that has it) writes the same record:
  "delay" for a pass whose next chunks wait, "" for one without a chunk to plan, else why they ran: ski_rental,
  deadline (a TTFT objective), no_wait, or idle (no replica decodes). Passes with nothing to run are left out, but for the
  first in a row. Its further fields: forward_ct, the forward planned (of two records with the same one, the first launched
  nothing); planned, this rank's chunks as [cached tokens, new tokens], to compare with the step's chunks; decode_kv, the
  cached tokens of each of its decodes; predicted_ms, the pass's latency by the cost model; plan_ms, the time the plan
  took; pass_ms, the same with the exchange of the ranks' states.
"""
from __future__ import annotations

import time
from collections import deque
from typing import TYPE_CHECKING, Any, Callable

from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.runtime_context import get_parallel

from ivsg import forward_gate
from ivsg.rank_log import write_rank_log_record

if TYPE_CHECKING:
    from sglang.srt.managers.atom_prefill_delayer import ATOMPrefillDecision, ATOMPrefillDelayer
    from sglang.srt.managers.prefill_delayer import PrefillDelayer, _NegotiateOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tcp_slo_planner import PassPlan, RankState, TCPSLOPlanner
    from sglang.srt.managers.tcp_slo_prefill import TCPSLOPrefill
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.model_executor.runner.eager_runner import EagerRunner
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner

_open_steps: dict[int, dict] = {}     # forward_ct → its step row, from launch to result
_launching_step: dict | None = None   # the row of the forward inside run_batch, for the runner hooks
_forward_cts_awaiting_device_time: deque[int] = deque()   # launched, GPU time not reported, oldest first
_device_timer_reporter_added = False
_atom_release_reason: str | None = None   # what released the ATOM delayer's hold in the decision being made
_atom_interval_holds = 0                  # the passes the ATOM delayer's decode interval had held at its last decision
_tcp_slo_planning: tuple[list[RankState], int] | None = None   # the ranks' states sarathi-tcp-slo last planned on, and
                                                               # the plan's ns
_tcp_slo_idle = False                     # whether its last plan had nothing to run


def batch_contents(batch: ScheduleBatch) -> dict:
    """The step row's fields read from a batch at launch: forward_mode, local_tokens,
    tokens_per_rank, decodes, decode_kv_tokens, chunks.

    A DECODE batch's seq_lens already count the token being decoded (schedule_batch.py:3613), so
    each decode's cached tokens are seq_len - 1. An EXTEND or MIXED batch has every row's
    prefix_lens and extend_lens; its decode rows are batch.decoding_reqs: the running decodes that
    a mixed chunk appends (scheduler.py:4272, schedule_batch.py:3209-3210), or every row of a
    decode batch that DP attention converted to 1-token extends (schedule_batch.py:3243-3247). A
    prefill-only batch has none (scheduler.py:4288). An IDLE batch has no rows.
    """
    mode = batch.forward_mode
    if mode.is_idle():
        rows, decoding_ids = [], set()
    elif mode.is_decode():
        rows = [(req, seq_len - 1, 1) for req, seq_len in zip(batch.reqs, batch.seq_lens_cpu.tolist(), strict=True)]
        decoding_ids = {id(req) for req in batch.reqs}
    else:
        rows = list(zip(batch.reqs, batch.prefix_lens, batch.extend_lens, strict=True))
        decoding_ids = {id(req) for req in batch.decoding_reqs or ()}
    decode_kv_tokens = [prefix_tokens for req, prefix_tokens, _ in rows if id(req) in decoding_ids]
    return {"forward_mode": mode.name,
            "local_tokens": sum(new_tokens for _, _, new_tokens in rows),
            "tokens_per_rank": batch.global_num_tokens,
            "decodes": len(decode_kv_tokens),
            "decode_kv_tokens": sum(decode_kv_tokens),
            "chunks": [{"rid": req.rid, "prefix_tokens": prefix_tokens, "chunk_tokens": new_tokens}
                       for req, prefix_tokens, new_tokens in rows if id(req) not in decoding_ids]}


def around_run_batch(run_batch: Callable, scheduler: Scheduler, batch: ScheduleBatch,
                     pp_proxy_tensors=None) -> Any:
    """AROUND Scheduler.run_batch (scheduler.py:4490): opens the row of the forward_ct that
    run_batch assigns (:4497-4498) with the launch time and batch_contents, and queues it for its
    GPU time, and tells ivsg.forward_gate the forward launched (the next scheduling pass builds the one after).
    The first call adds report_device_time to the device timer, which no forward has
    used yet: it is installed (scheduler.py:649) after the CUDA graph capture (:563).
    Parameters and return value are run_batch's. Fails if the forward ran no model runner.
    """
    global _launching_step, _device_timer_reporter_added
    launch_ns = time.monotonic_ns()
    if not _device_timer_reporter_added:
        device_timer = scheduler.metrics_reporter.forward_pass_device_timer
        assert device_timer is not None, "the step log needs SGLANG_ENABLE_METRICS_DEVICE_TIMER=1"
        device_timer.add_reporter(report_device_time)
        _device_timer_reporter_added = True
    forward_ct = scheduler.forward_ct + 1
    forward_gate.note_launch(forward_ct)
    _launching_step = _open_steps[forward_ct] = {
        "record": "step", "rank": get_parallel().attn_dp_rank, "forward_ct": forward_ct,
        "launch_ns": launch_ns, **batch_contents(batch)}
    _forward_cts_awaiting_device_time.append(forward_ct)
    batch_result = run_batch(scheduler, batch, pp_proxy_tensors)
    assert batch.forward_iter == forward_ct and "graph_mode" in _launching_step, _launching_step
    _launching_step = None
    return batch_result


def mark_forward(graph_mode: str, padding_mode: DpPaddingMode | None, padded_tokens: int) -> None:
    """Add the realised graph mode, DP padding mode and padded tokens (the rows the forward ran) to
    the row of the forward inside run_batch. Fails outside run_batch, or on a second model runner."""
    assert _launching_step is not None and "graph_mode" not in _launching_step, _launching_step
    _launching_step.update(graph_mode=graph_mode, padding_mode=None if padding_mode is None else padding_mode.name,
                           padded_tokens=padded_tokens)


def after_decode_graph_execute(logits_output, runner: DecodeCudaGraphRunner, forward_batch: ForwardBatch,
                               pp_proxy_tensors=None) -> None:
    """AFTER DecodeCudaGraphRunner.execute (decode_cuda_graph_runner.py:1598). The replay pads the
    batch to the capture bucket of the largest rank's, runner.bs requests of captured_req_width
    tokens (:1480-1486, 1579), and gathers in the graph's mode, MAX_LEN on CUDA (:1085), whenever
    DP attention synchronises the batch. The live forward_batch is not padded."""
    dp_synchronised = forward_batch.global_num_tokens_cpu is not None
    mark_forward("decode_graph", DpPaddingMode.get_default_mode_in_cuda_graph() if dp_synchronised else None,
                 runner.bs * runner.captured_req_width)


def after_prefill_graph_execute(logits_output, runner: PrefillCudaGraphRunner, forward_batch: ForwardBatch,
                                **kwargs) -> None:
    """AFTER PrefillCudaGraphRunner.execute (prefill_cuda_graph_runner.py:2246). forward_batch holds
    the DP padding (model_runner.py:1977; MAX_LEN, forward_batch_info.py:1705-1717), which the
    replay pads further to a capture bucket (prefill_cuda_graph_runner.py:1781-1782, 1799)."""
    mark_forward("prefill_graph", forward_batch.dp_padding_mode,
                 runner._pad_to_bucket(runner.raw_num_tokens, runner.capture_num_tokens))


def after_eager_execute(logits_output, runner: EagerRunner, forward_batch: ForwardBatch,
                        pp_proxy_tensors=None, **kwargs) -> None:
    """AFTER EagerRunner.execute (eager_runner.py:209). forward_batch holds the DP-padded inputs
    (model_runner.py:1977, forward_batch_info.py:1847) until post_forward_mlp_sync_batch, which
    runs after this hook (model_runner.py:2029)."""
    mark_forward("eager", forward_batch.dp_padding_mode, len(forward_batch.input_ids))


def after_process_batch_result(return_value: None, scheduler: Scheduler, batch: ScheduleBatch,
                               result) -> None:
    """AFTER Scheduler.process_batch_result (scheduler.py:4921): closes the row of
    batch.forward_iter with the time its result has been processed, the waiting queue, and the KV
    tokens held by requests (pool_stats_observer.py:238), then writes it to the log."""
    step = _open_steps.pop(batch.forward_iter)
    step["result_ns"] = time.monotonic_ns()
    step["waiting_requests"] = len(scheduler.waiting_queue)
    step["waiting_tokens"] = sum(req.seqlen for req in scheduler.waiting_queue)
    step["kv_tokens_in_use"] = scheduler.pool_stats_observer.get_pool_stats().full_num_used
    write_rank_log_record("steplog", HOOK_TARGETS, step)


def report_device_time(t: float, category: str) -> None:
    """Reporter added to the device timer, which calls it with keyword arguments: t, the GPU time
    in seconds of the oldest forward whose time was not reported yet, and category, the timer's
    label. Writes a device_time record. Fails if no launched forward is waiting for one."""
    forward_ct = _forward_cts_awaiting_device_time.popleft()
    write_rank_log_record("steplog", HOOK_TARGETS, {
        "record": "device_time", "forward_ct": forward_ct, "gpu_ms": t * 1000, "category": category})


def after_negotiate_prefill(decision: _NegotiateOutput, delayer: PrefillDelayer, *args, **kwargs) -> None:
    """AFTER PrefillDelayer._negotiate_should_allow_prefill (prefill_delayer.py:144), a collective
    run once per scheduling pass on every rank (:395-397, 447). Writes a delayer_decision record:
    whether this pass may prefill, SGLang's reason, and which ranks had a prefill ready
    (input_estimation, :204-214). The negotiation's own arguments are not used."""
    write_rank_log_record("steplog", HOOK_TARGETS, {
        "record": "delayer_decision", "time_ns": time.monotonic_ns(), "allow": decision.output_allow,
        "reason": decision.output_reason, "prefillable": decision.input_estimation})


def after_atom_fire(released: bool, delayer: ATOMPrefillDelayer, reason: str, g_pending: int) -> None:
    """AFTER ATOMPrefillDelayer._fire (atom_prefill_delayer.py:1000), which _decide calls, inside
    should_allow_prefill, on every release but the first call's and those with nothing to prefill: keeps its
    reason for after_atom_should_allow_prefill, the decision itself not carrying one."""
    global _atom_release_reason
    _atom_release_reason = reason


def after_atom_should_allow_prefill(decision: ATOMPrefillDecision, delayer: ATOMPrefillDelayer, *args,
                                    **kwargs) -> None:
    """AFTER ATOMPrefillDelayer.should_allow_prefill (atom_prefill_delayer.py:616), a collective run once per
    scheduling pass on every rank (ATOMPrefillGatePass, :1268-1303). Writes a delayer_decision record as
    after_negotiate_prefill does. prefillable counts the ranks with a prefill ready: a rank whose waiting head
    cannot be admitted is not one, though ATOM's alignment gate does not wait for it. A pass its decode interval held
    is told by the delayer's counter of them (_stat_hold_decode_interval, :857)."""
    global _atom_release_reason, _atom_interval_holds
    release_reason, _atom_release_reason = _atom_release_reason, None
    interval_holds, _atom_interval_holds = _atom_interval_holds, delayer._stat_hold_decode_interval
    held_reason = "interval" if _atom_interval_holds > interval_holds else "delay"
    ready = decision.prefillable_ranks
    write_rank_log_record("steplog", HOOK_TARGETS, {
        "record": "delayer_decision", "time_ns": time.monotonic_ns(), "allow": decision.allow,
        "reason": held_reason if not decision.allow else "" if ready == 0 else release_reason or "first",
        "prefillable": "none" if ready == 0 else "all" if ready == delayer.dp_size else "mixed"})


def around_tcp_slo_plan(plan: Callable, planner: TCPSLOPlanner, clock: float, ranks: list[RankState],
                        in_flight: bool = False) -> PassPlan:
    """AROUND TCPSLOPlanner.plan (tcp_slo_planner.py), which TCPSLOPrefill.begin_pass calls on every rank with the same
    states of all ranks: keeps them and the plan's time for around_tcp_slo_begin_pass."""
    global _tcp_slo_planning
    start_ns = time.monotonic_ns()
    pass_plan = plan(planner, clock, ranks, in_flight)
    _tcp_slo_planning = ranks, time.monotonic_ns() - start_ns
    return pass_plan


def around_tcp_slo_begin_pass(begin_pass: Callable, policy: TCPSLOPrefill, running_batch: ScheduleBatch) -> PassPlan:
    """AROUND TCPSLOPrefill.begin_pass (tcp_slo_prefill.py), run once per scheduling pass on every rank, before
    admission: writes the pass's delayer_decision record. The scheduler loops on passes with nothing to run while it has
    no work: only the first is logged, which ends a hold whose request went away."""
    from sglang.srt.managers.tcp_slo_planner import DECISIONS   # a module v0.5.22 has not
    global _tcp_slo_idle
    start_ns = time.monotonic_ns()
    pass_plan = begin_pass(policy, running_batch)
    end_ns = time.monotonic_ns()
    was_idle, _tcp_slo_idle = _tcp_slo_idle, pass_plan.latency == 0
    if was_idle and _tcp_slo_idle:
        return pass_plan
    ranks, plan_ns = _tcp_slo_planning
    decision = DECISIONS[pass_plan.decision]
    ready = sum(bool(state.prefills) for state in ranks)
    write_rank_log_record("steplog", HOOK_TARGETS, {
        "record": "delayer_decision", "time_ns": end_ns, "allow": decision != "held",
        "reason": {"held": "delay", "none": ""}.get(decision, decision),
        "prefillable": "none" if ready == 0 else "all" if ready == len(ranks) else "mixed",
        "forward_ct": forward_gate.building_forward_ct(),
        "planned": [[chunk.prefix, chunk.tokens] for chunk in pass_plan.chunks[policy.dp_rank]],
        "decode_kv": ranks[policy.dp_rank].decode_kv, "predicted_ms": pass_plan.latency,
        "plan_ms": plan_ns / 1e6, "pass_ms": (end_ns - start_ns) / 1e6})
    return pass_plan


AROUND_HOOKS = {"sglang.srt.managers.scheduler.Scheduler.run_batch": around_run_batch}
AFTER_HOOKS = {
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.execute":
        after_decode_graph_execute,
    "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.PrefillCudaGraphRunner.execute":
        after_prefill_graph_execute,
    "sglang.srt.model_executor.runner.eager_runner.EagerRunner.execute": after_eager_execute,
    "sglang.srt.managers.scheduler.Scheduler.process_batch_result": after_process_batch_result,
    "sglang.srt.managers.prefill_delayer.PrefillDelayer._negotiate_should_allow_prefill": after_negotiate_prefill,
}
HOOK_TARGETS = [*AROUND_HOOKS, *AFTER_HOOKS]
ATOM_DELAYER_MODULE = "sglang.srt.managers.atom_prefill_delayer"
ATOM_AFTER_HOOKS = {
    f"{ATOM_DELAYER_MODULE}.ATOMPrefillDelayer._fire": after_atom_fire,
    f"{ATOM_DELAYER_MODULE}.ATOMPrefillDelayer.should_allow_prefill": after_atom_should_allow_prefill,
}
TCP_SLO_MODULE = "sglang.srt.managers.tcp_slo_prefill"
TCP_SLO_AROUND_HOOKS = {
    "sglang.srt.managers.tcp_slo_planner.TCPSLOPlanner.plan": around_tcp_slo_plan,
    f"{TCP_SLO_MODULE}.TCPSLOPrefill.begin_pass": around_tcp_slo_begin_pass,
}
