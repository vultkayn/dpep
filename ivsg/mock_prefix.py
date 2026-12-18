"""Mock prefixes (PLAN §5): a request's first H input tokens get KV slots, on a hybrid model a recurrent
state too, and a radix-tree entry at admission, without compute, so only its new tokens are prefilled.

H travels in the request's kv_hints as the action "mock_prefix". Admission mode (D3): one AROUND
hook on PrefillAdder.add_one_req. The prefix is inserted unlocked. add_one_req then pins
req.last_node while it selects the admission (v0.5.22 schedule_policy.py:1372) and, if it admits
the request, locks it for the request (:1591), so no lock of this plugin outlives the call and no
abort path needs a hook. A request that admission turns away leaves its prefix in the tree as an
ordinary evictable entry: the next pass matches it again, or instantiates it again if it was
evicted meanwhile. Line numbers below are SGLang v0.5.22's.

sarathi-tcp-slo (SGLang's --tcp-slo-cost-model) plans a request's chunks before its admission, so before its prefix
is in the tree: around_cached_prefix, registered on a build that has the policy, tells it that the prefix is cached.

Hybrid models (linear-attention layers beside the full-attention ones, e.g. Qwen3.5's): a prefix is a
cache hit only up to a tree entry that also holds the recurrent state after its last token, one slot of
SGLang's state pool whatever the prefix's length. The mock prefix then takes one such slot too, without
compute (instantiate_mock_prefix). Admission copies it into the request's own working slot, as for any hit
(unified_cache/components/mamba.py finalize_match_result_in_cache), so requests that share the prefix share
its state. Line numbers for these are those of SGLang 83c3d06119, whose cache the commit of
agentic_prefill/native/native.yaml keeps: the hybrid path is written for it, v0.5.22's tree has other names.

Log: <IVSG_LOG_DIR>/mock_prefix/rank<attention-DP rank>.jsonl (ivsg.rank_log), records:
- hooks: the targets below, written first;
- mock_prefix: rid, prefix_tokens, start_ns and end_ns of the instantiation (host monotonic clock,
  shared by the ranks), outcome: instantiated, or turned_away while the pools cannot hold the prefix.
  On a hybrid model also free_state_slots, the state pool's free slots afterwards (cached states,
  which SGLang evicts on demand, not counted), and, if turned away, short_of: kv_tokens or state_slots.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable

from sglang.srt.managers.schedule_policy import AddReqResult
from sglang.srt.mem_cache.allocation import alloc_token_slots
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

from ivsg import MOCK_PREFIX_ACTION_TYPE, MOCK_PREFIX_ACTION_VERSION, admission_gate, forward_gate
from ivsg.rank_log import write_rank_log_record

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.managers.tcp_slo_prefill import TCPSLOPrefill
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent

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


def state_component(tree_cache: BasePrefixCache) -> MambaComponent:
    """The tree's component for the recurrent states (unified_cache/components/mamba.py), which
    takes and frees their slots. Fails in the modes whose cached states are not plain slots of the state pool."""
    component = tree_cache.components[ComponentType.MAMBA]
    assert not tree_cache.token_to_kv_pool_allocator.pools_share_memory, "mock states: not with --enable-unified-memory"
    assert not component.quantizes_checkpoints, "mock states: not with --enable-int8-mamba-checkpoint"
    assert not component.host_only_checkpoint, "mock states: not with SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT"
    return component


def state_slots_short(req: Req, adder: PrefillAdder) -> bool:
    """Whether the state pool, its free slots and its evictable cached states, cannot hold the mock state and what
    the batch under construction then takes: every admitted request's and req's working and tracking slots that it
    does not hold yet. SGLang's admission does not count state slots, and a batch built without room for them kills
    the scheduler (allocation.py:258 ensure_mamba_capacity, kv/state_storage.py acquire).

    Side effect: gives the free list back the slots that the waiting-queue walk took ahead for its matches
    (scheduler.py:5202 alloc_group_begin), which no count sees; later matches take theirs one by one."""
    tree_cache = adder.tree_cache
    state = tree_cache.token_to_kv_pool_allocator.state
    state.slots.alloc_group_end()
    need = 1 + sum(state.pending_request_slots(tree_cache.req_to_token_pool, request)
                   for request in [*adder.can_run_list, req])
    return state.slots.available_size() + tree_cache.mamba_evictable_size() < need


def mock_prefix_shortage(req: Req, adder: PrefillAdder, prefix_tokens: int) -> str | None:
    """What cannot hold a mock prefix of prefix_tokens for req now: "kv_tokens" while adder.rem_total_tokens (free +
    evictable KV tokens, minus what running and admitted requests reserve; prefill_budget.py:95-102) is below it,
    "state_slots" on a hybrid model whose state pool is short (state_slots_short); None if there is room."""
    if adder.rem_total_tokens < prefix_tokens:
        return "kv_tokens"
    if adder.tree_cache.supports_mamba() and state_slots_short(req, adder):
        return "state_slots"
    return None


def instantiate_mock_prefix(req: Req, adder: PrefillAdder, prefix_tokens: int) -> None:
    """Give req's first prefix_tokens input ids KV slots and an unlocked radix-tree entry, without
    compute, then match req against the tree again so that admission sees them as a cache hit.

    req: a waiting request, already matched against the tree in this pass (scheduler.py:4136).
    adder: the pass's PrefillAdder, whose tree cache is used; there is room (mock_prefix_shortage is None).
    prefix_tokens: H, a multiple of the page size, below the request's input length.
    On a hybrid model the entry also gets one state slot, whose content is left as it is (zeros, or the finite
    values of an earlier state: memory_pool.py's pools start at zero): latency does not depend on it, as for the KV.
    Side effects: allocates H KV slots (and the state slot), evicting unlocked tree entries if needed
    (allocation.py:152-171); the insert frees the KV slots of any part of the prefix the tree already
    holds (unified_tree_core.py:1333-1350); the match updates req's prefix fields and, on a hybrid model,
    takes req's working state slot.
    """
    tree_cache = adder.tree_cache
    states = state_component(tree_cache) if tree_cache.supports_mamba() else None
    state_slot = None if states is None else states._try_alloc_mamba_slot()
    assert states is None or state_slot is not None, (req.rid, "no state slot for the mock prefix")
    slots = alloc_token_slots(tree_cache, prefix_tokens)
    key = RadixKey(token_ids=req.origin_input_ids[:prefix_tokens], extra_key=req.extra_key,
                   cache_salt=req.cache_salt)
    if states is None:
        tree_cache.insert(InsertParams(key=key, value=slots))
    elif tree_cache.insert(InsertParams(key=key, value=slots, mamba_value=state_slot)).mamba_exist:
        states._free_mamba_value(state_slot)   # the entry had a state already, which stays
    req.init_next_round_input(tree_cache)
    assert req.prefix_len >= prefix_tokens, (req.rid, req.prefix_len, prefix_tokens)


def around_add_one_req(add_one_req: Callable, adder: PrefillAdder, req: Req, has_chunked_req: bool,
                       truncation_align_size: int | None) -> AddReqResult:
    """AROUND PrefillAdder.add_one_req (schedule_policy.py:1336), which the waiting-queue walk calls
    for each request right after matching it (scheduler.py:4136-4150).

    A request its admission gate (ivsg.admission_gate) or its forward gate (ivsg.forward_gate) holds stops
    the walk with OTHER and waits: not NO_TOKEN, which would mark the running batch full
    (scheduler.py:4151-4156). If the tree does not
    hold the request's mock prefix (rounded down to the page size), instantiate it first, so admission
    charges only the new tokens and max_new_tokens (:1346-1356). While the pools cannot hold the
    prefix (mock_prefix_shortage), return NO_TOKEN without calling add_one_req: the walk stops as on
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
        shortage = mock_prefix_shortage(req, adder, prefix_tokens)
        if shortage is None:
            instantiate_mock_prefix(req, adder, prefix_tokens)
        record = {"record": "mock_prefix", "rid": req.rid, "prefix_tokens": prefix_tokens,
                  "start_ns": start_ns, "end_ns": time.monotonic_ns(),
                  "outcome": "instantiated" if shortage is None else "turned_away"}
        if adder.tree_cache.supports_mamba():
            record["free_state_slots"] = adder.tree_cache.token_to_kv_pool_allocator.state_slots.available_size()
            if shortage is not None:
                record["short_of"] = shortage
        write_rank_log_record("mock_prefix", [ADD_ONE_REQ_TARGET], record)
        if shortage is not None:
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
