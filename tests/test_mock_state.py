"""ivsg.mock_prefix's mock recurrent state (hybrid models) against SGLang's own objects: its radix cache with the Mamba
component, its state-slot allocator and its PrefillAdder, on small CPU pools. The waiting-queue walk, the batch's
slots and a request's end are SGLang's calls in the scheduler's order; no forward runs.

Runs where the SGLang of agentic_prefill/native/native.yaml imports (its venv on the node, or a checkout with
PYTHONPATH=<sglang>/python), skipped elsewhere (v0.5.22 has no such test kit):
    python tests/test_mock_state.py
"""
import importlib
import importlib.util
import sys
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from client import requests

HAS_TEST_KIT = (importlib.util.find_spec("sglang") is not None
                and importlib.util.find_spec("sglang.test") is not None
                and importlib.util.find_spec("sglang.test.kits") is not None)
if HAS_TEST_KIT:
    from sglang.srt.managers.req_types import FINISH_LENGTH
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
    from sglang.srt.mem_cache.allocation import alloc_req_slots, alloc_token_slots
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.test.kits.unified_radix_cache.config import CacheConfig
    from sglang.test.kits.unified_radix_cache.fixtures import build_fixture, node_device_value
    mock_prefix = importlib.import_module("ivsg.mock_prefix")

KERNEL_CHUNK = 4       # in place of SGLang's 64: states are tracked at whole chunks from the request's cached prefix
CONTEXT = list(range(1000, 1034))   # 34 ids, off the kernel chunks' grid as the populations' K_d - 1
SLOTS_PER_REQUEST = 3  # a request's working slot and its two tracking slots (overlap scheduling)


@unittest.skipUnless(HAS_TEST_KIT, "SGLang's test kit does not import here; runs in the native environment")
class MockStateTest(unittest.TestCase):
    def build(self, state_slots: int = 20, kv_tokens: int = 256, **config) -> None:
        with mock.patch("sglang.test.kits.unified_radix_cache.fixtures.get_device", return_value="cpu"):
            self.cache, self.allocator, self.table = build_fixture(
                CacheConfig(page_size=1, components=(ComponentType.FULL, ComponentType.MAMBA),
                            enable_mamba_extra_buffer=True, mamba_cache_size=state_slots, kv_size=kv_tokens,
                            hybrid_cache_checkpoints_level=2, **config),
                mamba_cache_chunk_size=KERNEL_CHUNK)
        self.state_slots, self.kv_tokens = state_slots, kv_tokens
        self.storage = kv_storage_of(self.table, self.allocator)
        self.records = []
        patcher = mock.patch.object(mock_prefix, "write_rank_log_record",
                                    lambda name, targets, record: self.records.append(record))
        patcher.start()
        self.addCleanup(patcher.stop)

    def request(self, rid: str, new_ids: list[int], context: list[int] = CONTEXT, max_new_tokens: int = 1) -> "Req":
        req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", [*context, *new_ids]),
                  sampling_params=SamplingParams(temperature=0, max_new_tokens=max_new_tokens))
        hints = requests.request_kv_hints(rid, len(context), None, None)
        req.kv_hints = SimpleNamespace(actions=[SimpleNamespace(**action) for action in hints["actions"]])
        return req

    def walk(self, *queue: "Req") -> list["Req"]:
        """One pass of the scheduler's waiting-queue walk over queue (scheduler.py _get_new_batch_prefill_raw), then
        the admitted requests' rows, state slots and KV (allocation.py alloc_for_extend). Returns them."""
        adder = PrefillAdder(page_size=1, tree_cache=self.cache, token_to_kv_pool_allocator=self.allocator,
                             running_batch=None, new_token_ratio=1.0, rem_input_tokens=10 ** 6, rem_chunk_tokens=None)
        slots = self.allocator.state_slots
        slots.alloc_group_begin(len(queue))
        for req in queue:
            req.init_next_round_input(self.cache)
            result = mock_prefix.around_add_one_req(PrefillAdder.add_one_req, adder, req, False, None)
            if result != AddReqResult.CONTINUE:
                if not (adder.can_run_list and adder.can_run_list[-1] is req):   # Scheduler._drop_unadmitted_match
                    req.kv.mamba_cow_src_index, req.kv.mamba_needs_clear = None, False
                    if req.kv.holds_mamba:
                        self.storage.release_state_slot(req)
                break
        slots.alloc_group_end()
        admitted = list(adder.can_run_list)
        if admitted:
            alloc_req_slots(self.storage, self.allocator.state, admitted, self.cache)
        for req in admitted:
            row, prefix = req.kv.req_pool_idx, self.cache.prefix_device_indices(req)
            self.table.write((row, slice(0, req.prefix_len)), prefix)
            self.table.write((row, slice(req.prefix_len, req.extend_end)),
                             alloc_token_slots(self.cache, req.extend_end - req.prefix_len))
            req.kv.kv_committed_len = req.kv.kv_allocated_len = req.extend_end
            tracked = (req.extend_end - req.prefix_len) // KERNEL_CHUNK * KERNEL_CHUNK
            req.kv.mamba_last_track_seqlen = req.prefix_len + tracked if tracked else None
        return admitted

    def finish(self, req: "Req") -> None:
        """The request's end (RequestRetirer.release): its KV up to its last tracked state goes to the tree with
        that state, the rest, its slots and its row back to the pools."""
        req.finished_reason = FINISH_LENGTH(length=1)
        release_kv_cache(req, self.cache, checkpoint=True)

    def state_of(self, tokens: int, req: "Req"):
        """The state slot that req's match at depth tokens copies from."""
        self.assertEqual(req.prefix_len, tokens)
        state = node_device_value(self.cache, req.last_node, ComponentType.MAMBA)
        self.assertEqual(req.kv.mamba_cow_src_index.tolist(), state.tolist())
        return state.item()

    def assert_nothing_leaked(self) -> None:
        """Once no request runs: every KV token and state slot is free or in the tree, evictable."""
        self.cache.sanity_check()
        self.assertEqual(self.allocator.available_size() + self.cache.full_evictable_size(), self.kv_tokens)
        self.assertEqual(self.allocator.state_slots.available_size() + self.cache.mamba_evictable_size(),
                         self.state_slots)

    def test_admitted_as_a_hit_that_copies_the_mock_state(self):
        self.build()
        req = self.request("first", list(range(10)))
        self.assertEqual(self.walk(req), [req])
        self.state_of(len(CONTEXT), req)
        self.assertEqual((req.extend_len, req.kv.mamba_needs_clear), (10, False))   # its new tokens alone are computed
        self.assertIsNone(req.mamba_branching_seqlen)   # no recomputation from an earlier state
        self.assertEqual([record["outcome"] for record in self.records], ["instantiated"])
        # One slot for the mock state, then the request's: its working slot alone is taken when the record is written.
        self.assertEqual(self.records[0]["free_state_slots"], self.state_slots - 2)
        self.assertEqual(self.allocator.state_slots.available_size(), self.state_slots - 1 - SLOTS_PER_REQUEST)
        self.finish(req)
        self.assert_nothing_leaked()

    def test_every_later_request_reuses_the_one_mock_state(self):
        self.build(kv_tokens=512)
        states = []
        for index in range(6):   # one at a time, as a replica's injections
            req = self.request(f"injection-{index}", [2000 + 100 * index + i for i in range(10)])
            self.assertEqual(self.walk(req), [req])
            states.append(self.state_of(len(CONTEXT), req))
            self.finish(req)
        self.assertEqual(len(set(states)), 1)
        self.assertEqual([record["rid"] for record in self.records], ["injection-0"])
        self.assert_nothing_leaked()

    def test_a_population_shares_a_batch(self):
        # Decodes with a context each, admitted in one pass: 1 mock state and SLOTS_PER_REQUEST each.
        self.build()
        contexts = [[10_000 * (index + 1) + i for i in range(34)] for index in range(5)]
        population = [self.request(f"decode-{index}", [7], context, max_new_tokens=8)
                      for index, context in enumerate(contexts)]
        self.assertEqual(self.walk(*population), population)
        self.assertEqual({req.extend_len for req in population}, {1})
        self.assertEqual(self.allocator.state_slots.available_size(), 0)   # 5 x 4 of 20: none to spare
        for req in population:
            self.finish(req)
        self.assert_nothing_leaked()

    def test_turned_away_while_the_state_slots_are_short(self):
        # A fifth decode's slots are missing: admitted, it would leave the batch without its tracking slots, which
        # kills the scheduler (StateSlotsExhausted).
        self.build(state_slots=19)
        contexts = [[10_000 * (index + 1) + i for i in range(34)] for index in range(5)]
        population = [self.request(f"decode-{index}", [7], context, max_new_tokens=8)
                      for index, context in enumerate(contexts)]
        self.assertEqual(self.walk(*population), population[:4])
        self.assertEqual((self.records[-1]["outcome"], self.records[-1]["short_of"]), ("turned_away", "state_slots"))
        self.assertEqual(population[4].prefix_len, 0)
        free_before = self.allocator.available_size(), self.allocator.state_slots.available_size()
        self.assertEqual(self.walk(population[4]), [])   # asked again: still short, nothing changed
        self.assertEqual((self.allocator.available_size(), self.allocator.state_slots.available_size()), free_before)
        self.finish(population[0])                       # its state is cached: evictable, so there is room
        self.assertEqual(self.walk(population[4]), [population[4]])
        for req in population[1:]:
            self.finish(req)
        self.assert_nothing_leaked()

    def test_slots_set_aside_for_the_queue_count_as_free(self):
        # The walk takes a slot ahead per waiting request: 5 of the 7 here. Not counted, they would turn the first
        # request away in every pass, with nothing running to end and make room.
        self.build(state_slots=7)
        queue = [self.request(f"decode-{index}", [7], [10_000 * (index + 1) + i for i in range(34)])
                 for index in range(5)]
        self.assertEqual(self.walk(*queue), queue[:1])
        self.assertEqual(self.allocator.state_slots.available_size(), 7 - 1 - SLOTS_PER_REQUEST)
        self.finish(queue[0])
        self.assert_nothing_leaked()

    def test_the_mock_state_outlives_the_pool_turning_over(self):
        # The finished injections' states fill the pool; SGLang evicts the least recently used, not the shared one.
        self.build(state_slots=8, kv_tokens=1024)
        for index in range(20):
            req = self.request(f"injection-{index}", [2000 + 100 * index + i for i in range(10)])
            self.assertEqual(self.walk(req), [req])
            self.finish(req)
        self.assertEqual([record["rid"] for record in self.records], ["injection-0"])
        self.assert_nothing_leaked()

    def test_sessions_that_share_a_system_prompt(self):
        # E3's: two first turns whose mock prefixes share their first tokens, then a second turn of each, sent without a
        # mock prefix, which resumes from the last state its first turn saved, not from the shared part.
        self.build(kv_tokens=512)
        contexts = [CONTEXT[:16] + list(range(base, base + 18)) for base in (3000, 4000)]
        firsts = [self.request(f"first-{index}", list(range(10)), context) for index, context in enumerate(contexts)]
        self.assertEqual(self.walk(*firsts), firsts)
        for req in firsts:
            self.state_of(len(CONTEXT), req)
            self.assertIsNone(req.mamba_branching_seqlen)
        for req in firsts:
            self.finish(req)
        saved = len(CONTEXT) + 10 // KERNEL_CHUNK * KERNEL_CHUNK
        for index, context in enumerate(contexts):
            req = self.request(f"second-{index}", list(range(70, 80)), [*context, *range(10)])
            req.kv_hints = None
            self.assertEqual(self.walk(req), [req])
            self.state_of(saved, req)
            self.finish(req)
        self.assertEqual([record["outcome"] for record in self.records], ["instantiated"] * 2)
        self.assert_nothing_leaked()

    def test_a_state_evicted_alone_is_given_again(self):
        # The tree still holds the prefix's KV, which is no hit without its state: the second instantiation gives it
        # a state back, and the KV slots it brought go back to the pool.
        self.build()
        first = self.request("first", list(range(10)))
        self.walk(first)
        self.finish(first)
        self.cache.evict(EvictParams(mamba_num=self.state_slots))
        self.assertEqual(self.cache.mamba_evictable_size(), 0)
        req = self.request("second", list(range(50, 60)))
        self.assertEqual(self.walk(req), [req])
        self.state_of(len(CONTEXT), req)
        self.assertEqual([record["outcome"] for record in self.records], ["instantiated"] * 2)
        self.finish(req)
        self.assert_nothing_leaked()

    def test_an_entry_that_kept_its_state_keeps_one(self):
        # Instantiated although the tree holds it (not a case of the hook's): the second state slot is given back.
        self.build()
        req = self.request("twice", list(range(10)))
        adder = SimpleNamespace(tree_cache=self.cache)
        for _ in range(2):
            mock_prefix.instantiate_mock_prefix(req, adder, len(CONTEXT))
        self.assertEqual(self.allocator.state_slots.available_size(), self.state_slots - 2)   # the state, req's slot
        self.storage.release_state_slot(req)
        self.assert_nothing_leaked()

    def test_modes_without_plain_state_slots_fail(self):
        self.build(enable_int8_mamba_checkpoint=True)
        with self.assertRaisesRegex(AssertionError, "int8"):
            self.walk(self.request("int8", list(range(10))))


if __name__ == "__main__":
    unittest.main()
