"""Mock KV prefixes (PLAN §5): a request's first H input tokens get KV slots and a radix-tree
entry at admission, without compute, so only its new tokens are prefilled.

H travels in the request's kv_hints as the action "mock_prefix". Admission mode (D3): one AROUND
hook on PrefillAdder.add_one_req. The prefix is inserted unlocked. add_one_req then pins
req.last_node while it selects the admission (v0.5.22 schedule_policy.py:1372) and, if it admits
the request, locks it for the request (:1591), so no lock of this plugin outlives the call and no
abort path needs a hook. A request that admission turns away leaves its prefix in the tree as an
ordinary evictable entry: the next pass matches it again, or instantiates it again if it was
evicted meanwhile. Line numbers below are SGLang v0.5.22's.

sarathi-tcp-slo (SGLang's --tcp-slo-cost-model) plans a request's chunks before its admission, so before its prefix
is in the tree: around_cached_prefix, registered on a build that has the policy, tells it that the prefix is cached.

Log: <IVSG_LOG_DIR>/mock_prefix/rank<attention-DP rank>.jsonl (ivsg.rank_log), records:
- hooks: the targets below, written first;
- mock_prefix: rid, prefix_tokens, start_ns and end_ns of the instantiation (host monotonic clock,
  shared by the ranks), outcome: instantiated, or turned_away while the KV budget cannot hold the
  prefix.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable

from sglang.srt.managers.schedule_policy import AddReqResult
from sglang.srt.mem_cache.allocation import alloc_token_slots
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixKey

from ivsg import MOCK_PREFIX_ACTION_TYPE, MOCK_PREFIX_ACTION_VERSION, admission_gate, forward_gate
from ivsg.rank_log import write_rank_log_record

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.managers.tcp_slo_prefill import TCPSLOPrefill

ADD_ONE_REQ_TARGET = "sglang.srt.managers.schedule_policy.PrefillAdder.add_one_req"
CACHED_PREFIX_TARGET = "sglang.srt.managers.tcp_slo_prefill.TCPSLOPrefill.cached_prefix"


def mock_prefix_tokens(req: Req) -> int:
    """H, the request's mock prefix in tokens: the payload of its kv_hints action "mock_prefix", 0
    if it has none. Fails on an action version this plugin does not implement."""
    if req.kv_hints is None:
        return 0
    for action in req.kv_hints.actions:
        if action.action_type == MOCK_PREFIX_ACTION_TYPE:
            assert action.action_version == MOCK_PREFIX_ACTION_VERSION, action
            return action.payload["prefix_tokens"]
    return 0


def instantiate_mock_prefix(req: Req, adder: PrefillAdder, prefix_tokens: int) -> bool:
    """Give req's first prefix_tokens input ids KV slots and an unlocked radix-tree entry, without
    compute, then match req against the tree again so that admission sees them as a cache hit.

    req: a waiting request, already matched against the tree in this pass (scheduler.py:4136).
    adder: the pass's PrefillAdder, whose tree cache and live KV budget are used.
    prefix_tokens: H, a multiple of the page size, below the request's input length.
    Returns False, changing nothing, while adder.rem_total_tokens (free + evictable KV tokens,
    minus what running and admitted requests reserve; prefill_budget.py:95-102) cannot hold H.
    Side effects: allocates H slots, evicting unlocked tree entries if needed
    (allocation.py:152-171); the insert frees the slots of any part of the prefix the tree already
    holds (unified_tree_core.py:1333-1350); the match updates req's prefix fields.
    """
    if adder.rem_total_tokens < prefix_tokens:
        return False
    tree_cache = adder.tree_cache
    slots = alloc_token_slots(tree_cache, prefix_tokens)
    key = RadixKey(token_ids=req.origin_input_ids[:prefix_tokens], extra_key=req.extra_key,
                   cache_salt=req.cache_salt)
    tree_cache.insert(InsertParams(key=key, value=slots))
    req.init_next_round_input(tree_cache)
    assert req.prefix_len >= prefix_tokens, (req.rid, req.prefix_len, prefix_tokens)
    return True


def around_add_one_req(add_one_req: Callable, adder: PrefillAdder, req: Req, has_chunked_req: bool,
                       truncation_align_size: int | None) -> AddReqResult:
    """AROUND PrefillAdder.add_one_req (schedule_policy.py:1336), which the waiting-queue walk calls
    for each request right after matching it (scheduler.py:4136-4150).

    A request its admission gate (ivsg.admission_gate) or its forward gate (ivsg.forward_gate) holds stops
    the walk with OTHER and waits: not NO_TOKEN, which would mark the running batch full
    (scheduler.py:4151-4156). If the tree does not
    hold the request's mock prefix (rounded down to the page size), instantiate it first, so admission
    charges only the new tokens and max_new_tokens (:1346-1356). While the KV budget cannot hold the
    prefix, return NO_TOKEN without calling add_one_req: the walk stops as on
    any memory shortage (scheduler.py:4155-4176) and the request waits, never computing its prefix.
    A request SGLang aborted at validation keeps its kv_hints but has one input token and to_finish
    set (Req.set_finish_with_abort, schedule_batch.py:2125-2142), and is queued all the same
    (e.g. the prompt length check, scheduler.py:3119-3127): it gets no mock prefix and goes to
    add_one_req unchanged.
    Parameters and return value are add_one_req's. Writes one log record per instantiation or
    refusal.
    """
    if admission_gate.is_held(req) or forward_gate.is_held(req):
        return AddReqResult.OTHER
    prefix_tokens = mock_prefix_tokens(req) // adder.page_size * adder.page_size
    if req.to_finish is None and req.prefix_len < prefix_tokens:
        start_ns = time.monotonic_ns()
        instantiated = instantiate_mock_prefix(req, adder, prefix_tokens)
        end_ns = time.monotonic_ns()
        write_rank_log_record("mock_prefix", [ADD_ONE_REQ_TARGET], {
            "record": "mock_prefix", "rid": req.rid, "prefix_tokens": prefix_tokens,
            "start_ns": start_ns, "end_ns": end_ns, "outcome": "instantiated" if instantiated else "turned_away"})
        if not instantiated:
            return AddReqResult.NO_TOKEN
    return add_one_req(adder, req, has_chunked_req, truncation_align_size)


def around_cached_prefix(cached_prefix: Callable, policy: TCPSLOPrefill, req: Req) -> tuple[int, int]:
    """AROUND TCPSLOPrefill.cached_prefix (tcp_slo_prefill.py), sarathi-tcp-slo's lookup of a waiting request in the tree:
    (its cached tokens, those its admission takes from the KV room). A mock prefix counts as cached, as around_add_one_req
    makes it at admission; without this the policy would plan to compute it. All of it counts as taken from the room,
    which is what instantiate_mock_prefix asks for, even if the tree holds its first tokens for another request."""
    cached, locked = cached_prefix(policy, req)
    page_size = policy.scheduler.page_size
    prefix_tokens = mock_prefix_tokens(req) // page_size * page_size
    if req.to_finish is not None or cached >= prefix_tokens:
        return cached, locked
    return prefix_tokens, prefix_tokens
