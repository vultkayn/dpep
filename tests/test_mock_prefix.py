"""ivsg.mock_prefix (PLAN §5) against fake SGLang objects: the budget gate, one instantiation while
the tree holds the prefix, a turned-away request never admitted, no lock taken by the plugin (the
fake tree has no lock method); and ivsg.admission_gate, which it asks first: a held request until its
release; and ivsg.forward_gate, asked next: a request held until its rank builds its forward; and what
sarathi-tcp-slo is told of a prefix before admission. On a hybrid model, the mock state's slot too
(tests/test_mock_state.py tests it on SGLang's own cache). CPU only, no SGLang needed; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
The hook's target and parameters are checked against the real SGLang where it imports (the pod).
"""
import enum
import importlib
import importlib.util
import inspect
import json
import os
import pkgutil
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from client import requests


class FakeAddReqResult(enum.Enum):
    CONTINUE = enum.auto()
    NO_TOKEN = enum.auto()
    OTHER = enum.auto()


@dataclass
class FakeRadixKey:
    token_ids: list
    extra_key: str | None = None
    is_bigram: bool = False
    limit: int | None = None
    cache_salt: str | None = None


@dataclass
class FakeInsertParams:
    key: FakeRadixKey
    value: list
    mamba_value: int | None = None


class FakeTreeCache:
    """Inserted prefixes (key token ids → slots) and a count of allocated slots. Requests share no
    token (D10), so a request can only match a prefix inserted for itself."""

    def __init__(self):
        self.prefixes: dict[tuple, list] = {}
        self.allocated_slots = 0

    def supports_mamba(self) -> bool:
        return False

    def insert(self, params: FakeInsertParams) -> None:
        assert len(params.value) == len(params.key.token_ids)
        self.prefixes[tuple(params.key.token_ids)] = params.value

    def matched_tokens(self, token_ids: list, max_prefix_len: int) -> int:
        """The longest held prefix of token_ids, at most max_prefix_len tokens."""
        return max((len(p) for p in self.prefixes if len(p) <= max_prefix_len and tuple(token_ids[:len(p)]) == p),
                   default=0)


class FakeStateSlots:
    """SGLang's MambaSlotAllocator: free slots, and those the waiting-queue walk set aside for its matches."""

    def __init__(self, free: int, set_aside: int = 0):
        self.free, self.set_aside = free, set_aside

    def available_size(self) -> int:
        return self.free

    def alloc_group_end(self) -> None:
        self.free, self.set_aside = self.free + self.set_aside, 0


class FakeHybridTreeCache(FakeTreeCache):
    """A hybrid model's tree: a prefix matches only if it holds a state slot. Cached states are evictable."""

    def __init__(self, slots: FakeStateSlots, modes: dict | None = None):
        super().__init__()
        self.slots, self.states, self.req_to_token_pool = slots, {}, "table"
        self.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=False, state_slots=slots,
            state=SimpleNamespace(slots=slots, pending_request_slots=self.pending_request_slots))
        self.components = {"MAMBA": SimpleNamespace(
            **{"quantizes_checkpoints": False, "host_only_checkpoint": False, **(modes or {})},
            _try_alloc_mamba_slot=self.take_state_slot, _free_mamba_value=self.free_state_slot)}

    def supports_mamba(self) -> bool:
        return True

    def pending_request_slots(self, table: str, req: "FakeReq") -> int:
        """Its working slot unless a match took it, and two tracking slots."""
        assert table == self.req_to_token_pool
        return 3 - req.holds_working_slot

    def mamba_evictable_size(self) -> int:
        return len(self.states)

    def take_state_slot(self) -> str | None:
        if self.slots.free == 0:
            if not self.states:
                return None
            self.states.popitem()
            self.slots.free += 1
        self.slots.free -= 1
        return "slot"

    def free_state_slot(self, slot: str) -> None:
        assert slot == "slot"
        self.slots.free += 1

    def insert(self, params: FakeInsertParams) -> SimpleNamespace:
        super().insert(params)
        assert params.mamba_value is not None   # commit_insert_component_data's
        key = tuple(params.key.token_ids)
        mamba_exist = key in self.states
        self.states.setdefault(key, params.mamba_value)
        return SimpleNamespace(mamba_exist=mamba_exist)

    def matched_tokens(self, token_ids: list, max_prefix_len: int) -> int:
        self.prefixes, kept = {p: s for p, s in self.prefixes.items() if p in self.states}, self.prefixes
        try:
            return super().matched_tokens(token_ids, max_prefix_len)
        finally:
            self.prefixes = kept


def fake_alloc_token_slots(tree_cache: FakeTreeCache, num_tokens: int) -> list:
    tree_cache.allocated_slots += num_tokens
    return list(range(num_tokens))


class FakeReq:
    """A waiting request with the client's kv_hints envelope (as Req.kv_hints holds it, attributes)."""

    def __init__(self, rid: str, n_tokens: int, prefix_tokens: int | None, action_version: str = "1",
                 gate_id: str | None = None, release_forward_ct: int | None = None):
        self.rid, self.extra_key, self.cache_salt, self.prefix_len, self.to_finish = rid, None, None, 0, None
        self.origin_input_ids = list(range(n_tokens))   # one request per test, on a fresh tree
        self.holds_working_slot = False                 # hybrid models
        self.kv_hints = None
        if prefix_tokens is not None:
            hints = requests.request_kv_hints(rid, prefix_tokens, gate_id, release_forward_ct)
            hints["actions"][0]["action_version"] = action_version
            self.kv_hints = SimpleNamespace(actions=[SimpleNamespace(**a) for a in hints["actions"]])

    def init_next_round_input(self, tree_cache: FakeTreeCache) -> None:
        """As match_kv_cache: the longest held prefix, at most the input length - 1."""
        self.prefix_len = tree_cache.matched_tokens(self.origin_input_ids, len(self.origin_input_ids) - 1)
        if tree_cache.supports_mamba() and self.prefix_len and not self.holds_working_slot:
            assert tree_cache.take_state_slot() is not None   # finalize_match_result_in_cache's "Can not alloc"
            self.holds_working_slot = True


def fake_module(name: str, **attributes) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


FAKE_SGLANG = {name: fake_module(name) for name in ("sglang", "sglang.srt", "sglang.srt.managers",
                                                     "sglang.srt.mem_cache", "sglang.srt.mem_cache.unified_cache")}
FAKE_SGLANG |= {
    "sglang.srt.managers.schedule_policy": fake_module("schedule_policy", AddReqResult=FakeAddReqResult),
    "sglang.srt.mem_cache.allocation": fake_module("allocation", alloc_token_slots=fake_alloc_token_slots),
    "sglang.srt.mem_cache.base_prefix_cache": fake_module("base_prefix_cache", InsertParams=FakeInsertParams),
    "sglang.srt.mem_cache.radix_cache": fake_module("radix_cache", RadixKey=FakeRadixKey),
    "sglang.srt.mem_cache.unified_cache.component_type": fake_module("component_type",
                                                                     ComponentType=SimpleNamespace(MAMBA="MAMBA")),
    "sglang.srt.runtime_context": fake_module("runtime_context",
                                              get_parallel=lambda: SimpleNamespace(attn_dp_rank=2, attn_tp_rank=0)),
}
with mock.patch.dict(sys.modules, FAKE_SGLANG):
    for module_name in ("ivsg", "ivsg.rank_log", "ivsg.admission_gate", "ivsg.forward_gate", "ivsg.mock_prefix"):
        sys.modules.pop(module_name, None)
    mock_prefix = importlib.import_module("ivsg.mock_prefix")
    rank_log = sys.modules["ivsg.rank_log"]   # this file's instance, bound to the fakes above
    forward_gate = sys.modules["ivsg.forward_gate"]


def close_rank_logs() -> None:
    """Close and forget the logs a test opened, so that the next test opens its own."""
    for log_file in rank_log._log_files.values():
        log_file.close()
    rank_log._log_files.clear()
    rank_log._writes_rank_logs = None


class AroundAddOneReqTest(unittest.TestCase):
    def setUp(self):
        self.log_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.log_dir.cleanup)
        self.gate_dir = Path(self.log_dir.name) / "gates"
        self.gate_dir.mkdir()
        environment = mock.patch.dict(os.environ, {"IVSG_LOG_DIR": self.log_dir.name,
                                                   "IVSG_GATE_DIR": str(self.gate_dir)})
        environment.start()
        self.addCleanup(environment.stop)
        self.addCleanup(close_rank_logs)
        self.tree = FakeTreeCache()
        self.adder = SimpleNamespace(page_size=1, tree_cache=self.tree, rem_total_tokens=10 ** 6)
        self.admissions = []                        # (request, its prefix_len) per add_one_req call
        self.admission_result = FakeAddReqResult.CONTINUE
        forward_gate.note_launch(0)                 # a fresh scheduler process
        forward_gate._held_since.clear()
        forward_gate._passed_rids.clear()

    def add_one_req(self, adder, req, has_chunked_req, truncation_align_size):
        assert adder is self.adder and has_chunked_req is False and truncation_align_size is None
        self.admissions.append((req, req.prefix_len))
        return self.admission_result

    def walk_pass(self, req: FakeReq) -> FakeAddReqResult:
        """One pass of the waiting-queue walk over req: match it, then call the hooked add_one_req."""
        req.init_next_round_input(self.tree)
        return mock_prefix.around_add_one_req(self.add_one_req, self.adder, req, has_chunked_req=False,
                                              truncation_align_size=None)

    def mock_prefix_records(self) -> list[dict]:
        path = Path(self.log_dir.name) / "mock_prefix" / "rank2.jsonl"
        hooks, *records = map(json.loads, path.read_text().splitlines())
        self.assertEqual(hooks, {"record": "hooks", "rank": 2, "targets": [mock_prefix.ADD_ONE_REQ_TARGET]})
        return records

    def test_request_without_mock_prefix_is_untouched(self):
        req = FakeReq("plain", 100, prefix_tokens=None)
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)
        self.assertEqual(self.admissions, [(req, 0)])
        self.assertEqual(self.tree.allocated_slots, 0)
        self.assertFalse((Path(self.log_dir.name) / "mock_prefix").exists())

    def test_instantiated_then_admitted_as_a_cache_hit(self):
        req = FakeReq("hit", 610, prefix_tokens=600)
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)
        self.assertEqual(self.admissions, [(req, 600)])
        self.assertEqual(self.tree.allocated_slots, 600)
        self.assertIn(tuple(req.origin_input_ids[:600]), self.tree.prefixes)
        [record] = self.mock_prefix_records()
        self.assertLessEqual(record.pop("start_ns"), record.pop("end_ns"))
        self.assertEqual(record, {"record": "mock_prefix", "rid": "hit", "prefix_tokens": 600,
                                  "outcome": "instantiated"})

    def test_one_instantiation_while_the_tree_holds_the_prefix(self):
        req = FakeReq("refused", 610, prefix_tokens=600)
        self.admission_result = FakeAddReqResult.NO_TOKEN   # admission turns it away once
        self.walk_pass(req)
        self.admission_result = FakeAddReqResult.CONTINUE
        self.walk_pass(req)
        self.assertEqual(self.admissions, [(req, 600), (req, 600)])
        self.assertEqual(self.tree.allocated_slots, 600)
        self.assertEqual(len(self.mock_prefix_records()), 1)

    def test_instantiated_again_once_evicted_or_partly_evicted(self):
        req = FakeReq("evicted", 610, prefix_tokens=600)
        self.walk_pass(req)
        self.tree.prefixes = {tuple(req.origin_input_ids[:300]): list(range(300))}  # its tail evicted
        self.walk_pass(req)
        self.assertEqual(self.admissions, [(req, 600), (req, 600)])
        self.assertEqual([r["outcome"] for r in self.mock_prefix_records()], ["instantiated"] * 2)

    def test_turned_away_while_the_budget_cannot_hold_the_prefix(self):
        req = FakeReq("waits", 610, prefix_tokens=600)
        self.adder.rem_total_tokens = 599
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.NO_TOKEN)
        self.assertEqual((self.admissions, self.tree.allocated_slots, self.tree.prefixes), ([], 0, {}))
        self.adder.rem_total_tokens = 600
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)
        self.assertEqual(self.admissions, [(req, 600)])
        self.assertEqual([r["outcome"] for r in self.mock_prefix_records()], ["turned_away", "instantiated"])

    def test_prefix_rounded_down_to_the_page_size(self):
        self.adder.page_size = 16
        req = FakeReq("paged", 610, prefix_tokens=600)
        self.walk_pass(req)
        self.assertEqual(self.admissions, [(req, 592)])
        self.assertEqual(self.mock_prefix_records()[0]["prefix_tokens"], 592)

    def test_request_aborted_at_validation_is_untouched(self):
        # Req.set_finish_with_abort: one input token, to_finish set, still queued with its kv_hints.
        req = FakeReq("aborted", 610, prefix_tokens=600)
        req.origin_input_ids, req.to_finish = [0], "FINISH_ABORT"
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)
        self.assertEqual((self.admissions, self.tree.allocated_slots), ([(req, 0)], 0))
        self.assertFalse((Path(self.log_dir.name) / "mock_prefix").exists())

    def test_unknown_action_version_fails(self):
        with self.assertRaises(AssertionError):
            self.walk_pass(FakeReq("future", 610, prefix_tokens=600, action_version="2"))

    def test_held_until_its_gate_is_released(self):
        req = FakeReq("gated", 610, prefix_tokens=600, gate_id="S-c0-r0-a0")
        for _ in range(2):   # two walks while the gate is closed
            self.assertEqual(self.walk_pass(req), FakeAddReqResult.OTHER)
        self.assertEqual((self.admissions, self.tree.allocated_slots), ([], 0))
        self.assertEqual([path.name for path in self.gate_dir.iterdir()], ["S-c0-r0-a0.gated.held"])
        gate_log = Path(self.log_dir.name) / "admission_gate" / "rank2.jsonl"
        hooks, *records = map(json.loads, gate_log.read_text().splitlines())
        self.assertEqual(hooks["targets"], [mock_prefix.admission_gate.HOOK_TARGET])
        self.assertEqual([(record["record"], record["rid"], record["gate_id"]) for record in records],
                         [("held", "gated", "S-c0-r0-a0")])
        (self.gate_dir / "S-c0-r0-a0").touch()   # the client's release
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)
        self.assertEqual(self.admissions, [(req, 600)])

    def test_a_release_file_admits_from_the_forward_it_names(self):
        # Every process of an attention-TP group admits in the same pass, whenever in it the file appeared.
        req = FakeReq("numbered", 610, prefix_tokens=600, gate_id="g")
        forward_gate.note_launch(20)   # the pass builds forward 21
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.OTHER)
        (self.gate_dir / "g").write_text("23")   # client/inject.py release_gate
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.OTHER)
        forward_gate.note_launch(21)
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.OTHER)
        self.assertEqual((self.admissions, self.tree.allocated_slots), ([], 0))
        forward_gate.note_launch(22)   # the pass builds forward 23
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)
        self.assertEqual(self.admissions, [(req, 600)])


    def forward_gate_records(self) -> list[dict]:
        gate_log = Path(self.log_dir.name) / "forward_gate" / "rank2.jsonl"
        hooks, *records = map(json.loads, gate_log.read_text().splitlines())
        self.assertEqual(hooks["targets"], [forward_gate.HOOK_TARGET])
        for record in records:
            self.assertIsInstance(record.pop("time_ns"), int)
        return records

    def test_held_until_its_rank_builds_its_forward(self):
        req = FakeReq("placed", 610, prefix_tokens=600, release_forward_ct=12)
        forward_gate.note_launch(9)   # the pass builds forward 10
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.OTHER)
        forward_gate.note_launch(10)
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.OTHER)
        self.assertEqual((self.admissions, self.tree.allocated_slots), ([], 0))   # no prefix while held
        forward_gate.note_launch(11)   # the pass builds forward 12
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)
        self.assertEqual(self.admissions, [(req, 600)])
        self.admission_result = FakeAddReqResult.NO_TOKEN   # turned away by admission, asked again
        self.walk_pass(req)
        self.assertEqual(self.forward_gate_records(), [
            {"record": "held", "rid": "placed", "release_forward_ct": 12, "building_forward_ct": 10},
            {"record": "passed", "rid": "placed", "release_forward_ct": 12, "building_forward_ct": 12,
             "held_since_forward_ct": 10}])

    def test_a_late_request_passes_at_its_first_walk(self):
        req = FakeReq("late", 610, prefix_tokens=600, release_forward_ct=12)
        forward_gate.note_launch(13)   # its forward has been built already
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)
        self.assertEqual(self.forward_gate_records(), [
            {"record": "passed", "rid": "late", "release_forward_ct": 12, "building_forward_ct": 14,
             "held_since_forward_ct": None}])

    def test_both_gates_must_open(self):
        req = FakeReq("both", 610, prefix_tokens=600, gate_id="g", release_forward_ct=5)
        forward_gate.note_launch(4)   # its forward is being built, its release file absent
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.OTHER)
        (self.gate_dir / "g").touch()
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)

    def test_unknown_forward_gate_version_fails(self):
        req = FakeReq("future-gate", 610, prefix_tokens=600, release_forward_ct=5)
        req.kv_hints.actions[1].action_version = "2"
        with self.assertRaises(AssertionError):
            self.walk_pass(req)

    def hybrid(self, slots: FakeStateSlots, **modes) -> FakeHybridTreeCache:
        """The test's tree and adder for a hybrid model (tests/test_mock_state.py: the same on SGLang's own)."""
        self.tree = FakeHybridTreeCache(slots, modes)
        self.adder = SimpleNamespace(page_size=1, tree_cache=self.tree, rem_total_tokens=10 ** 6, can_run_list=[])
        return self.tree

    def test_a_hybrid_models_prefix_takes_one_state_slot(self):
        slots = FakeStateSlots(free=10)
        self.hybrid(slots)
        req = FakeReq("hybrid", 610, prefix_tokens=600)
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)
        self.assertEqual(self.admissions, [(req, 600)])
        self.assertEqual((self.tree.allocated_slots, len(self.tree.states), slots.free), (600, 1, 8))
        self.walk_pass(req)   # the tree holds it, state included: nothing more
        self.assertEqual((self.tree.allocated_slots, len(self.tree.states), slots.free), (600, 1, 8))
        [record] = self.mock_prefix_records()
        self.assertEqual((record["outcome"], record["free_state_slots"], "short_of" in record),
                         ("instantiated", 8, False))

    def test_a_hybrid_models_request_waits_for_state_slots(self):
        slots = FakeStateSlots(free=1, set_aside=2)   # 3 of the 4 slots the mock state and the request take
        self.hybrid(slots)
        req = FakeReq("waits", 610, prefix_tokens=600)
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.NO_TOKEN)
        self.assertEqual((self.admissions, self.tree.allocated_slots, self.tree.prefixes), ([], 0, {}))
        self.assertEqual((self.mock_prefix_records()[0]["short_of"], slots.free), ("state_slots", 3))
        slots.free += 1
        self.assertEqual(self.walk_pass(req), FakeAddReqResult.CONTINUE)
        self.assertEqual(self.admissions, [(req, 600)])
        self.adder.can_run_list, other = [FakeReq("admitted", 610, prefix_tokens=600)], FakeReq("next", 620, 615)
        slots.free = 6        # its own 4 and the admitted one's 3, less an evictable state: one too few
        self.tree.states = {}
        self.assertEqual(self.walk_pass(other), FakeAddReqResult.NO_TOKEN)

    def test_a_hybrid_models_kv_shortage_is_named(self):
        self.hybrid(FakeStateSlots(free=10))
        self.adder.rem_total_tokens = 599
        self.assertEqual(self.walk_pass(FakeReq("waits", 610, prefix_tokens=600)), FakeAddReqResult.NO_TOKEN)
        self.assertEqual(self.mock_prefix_records()[0]["short_of"], "kv_tokens")

    def test_a_state_evicted_alone_is_given_again(self):
        slots = FakeStateSlots(free=10)
        self.hybrid(slots)
        self.walk_pass(FakeReq("first", 610, prefix_tokens=600))
        self.tree.states.clear()          # the KV stays, which is no hit without its state
        slots.free += 1
        self.walk_pass(FakeReq("second", 610, prefix_tokens=600))
        self.assertEqual([prefix_len for _, prefix_len in self.admissions], [600, 600])
        self.assertEqual((len(self.tree.states), slots.free), (1, 10 - 1 - 2))   # the state, both working slots

    def test_state_modes_without_plain_slots_fail(self):
        for modes in ({"quantizes_checkpoints": True}, {"host_only_checkpoint": True}):
            self.hybrid(FakeStateSlots(free=10), **modes)
            with self.assertRaises(AssertionError):
                self.walk_pass(FakeReq("mode", 610, prefix_tokens=600))
        self.hybrid(FakeStateSlots(free=10)).token_to_kv_pool_allocator.pools_share_memory = True
        with self.assertRaises(AssertionError):
            self.walk_pass(FakeReq("mode", 610, prefix_tokens=600))


class AroundCachedPrefixTest(unittest.TestCase):
    """sarathi-tcp-slo's lookup of a waiting request: (its cached tokens, those its admission locks)."""

    def lookup(self, req: FakeReq, cached: int, locked: int, page_size: int = 1) -> tuple[int, int]:
        policy = SimpleNamespace(scheduler=SimpleNamespace(page_size=page_size))

        def cached_prefix(looked_up_by, looked_up):
            self.assertEqual((looked_up_by, looked_up), (policy, req))
            return cached, locked

        return mock_prefix.around_cached_prefix(cached_prefix, policy, req)

    def test_a_mock_prefix_counts_as_cached_before_admission_makes_it(self):
        # Admission asks for room for all of it, even if another request holds its first tokens.
        self.assertEqual(self.lookup(FakeReq("first", 610, prefix_tokens=600), 0, 0), (600, 600))
        self.assertEqual(self.lookup(FakeReq("partly", 610, prefix_tokens=600), 200, 0), (600, 600))
        self.assertEqual(self.lookup(FakeReq("paged", 610, prefix_tokens=600), 0, 0, page_size=16), (592, 592))

    def test_a_lookup_that_finds_the_prefix_is_kept(self):
        self.assertEqual(self.lookup(FakeReq("again", 610, prefix_tokens=600), 600, 0), (600, 0))
        self.assertEqual(self.lookup(FakeReq("longer", 610, prefix_tokens=600), 605, 605), (605, 605))
        self.assertEqual(self.lookup(FakeReq("later", 610, prefix_tokens=0), 400, 10), (400, 10))
        self.assertEqual(self.lookup(FakeReq("plain", 610, prefix_tokens=None), 0, 0), (0, 0))

    def test_an_aborted_request_is_untouched(self):
        req = FakeReq("aborted", 610, prefix_tokens=600)
        req.origin_input_ids, req.to_finish = [0], "FINISH_ABORT"
        self.assertEqual(self.lookup(req, 0, 0), (0, 0))


@unittest.skipUnless(importlib.util.find_spec("sglang"), "SGLang does not import here; runs on the pod")
class HookTargetTest(unittest.TestCase):
    def test_target_resolves_with_the_hooks_parameters(self):
        target_parameters = list(inspect.signature(pkgutil.resolve_name(mock_prefix.ADD_ONE_REQ_TARGET)).parameters)
        hook_parameters = list(inspect.signature(mock_prefix.around_add_one_req).parameters)
        self.assertEqual(target_parameters[1:], hook_parameters[2:])   # after (self) and (original, self)

    @unittest.skipUnless(importlib.util.find_spec("sglang")
                         and importlib.util.find_spec("sglang.srt.managers.tcp_slo_prefill"), "a build without the policy")
    def test_the_policys_lookup_resolves_with_the_hooks_parameters(self):
        target = pkgutil.resolve_name(mock_prefix.CACHED_PREFIX_TARGET)
        self.assertEqual(list(inspect.signature(target).parameters)[1:],
                         list(inspect.signature(mock_prefix.around_cached_prefix).parameters)[2:])


if __name__ == "__main__":
    unittest.main()
