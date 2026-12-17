"""agentic_prefill's E1 and E2 on a hybrid model (e1/e1_qwen35.yaml, e2/e2_qwen35.yaml): their plans against
e1.yaml's and e2.yaml's, which they repeat on another model; the launch command; the model checks of the drivers, on
fake Hugging Face snapshots and a fake SGLang; the layer count that the traces are split by. CPU only; from the
repository root:
    python3 -m unittest tests.test_agentic_hybrid
The mock state itself: tests/test_mock_prefix.py, tests/test_mock_state.py.
"""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import yaml

from agentic_prefill.e1 import plan as e1_plan
from agentic_prefill.e1 import run as e1_run
from agentic_prefill.e2 import plan as e2_plan
from agentic_prefill.e2 import run as e2_run
from agentic_prefill.e2 import summarize as e2_summarize
from client import engine

REPOSITORY = Path(__file__).resolve().parent.parent
E1_CONFIG, E2_CONFIG = (REPOSITORY / "agentic_prefill" / name for name in ("e1/e1_qwen35.yaml", "e2/e2_qwen35.yaml"))
NODE = {"name": "test-node", "moe_config_dir": "/nonexistent/moe_configs"}
TEXT_ONLY = '{"language_model_only": true}'
SLOTS_PER_REQUEST = 5   # SGLang's state slots per running request with overlap scheduling: 3 + 2 tracking slots

FULL, LINEAR, SLIDING = "full_attention", "linear_attention", "sliding_attention"
QWEN35 = {"architectures": ["Qwen3_5MoeForConditionalGeneration"],
          "text_config": {"num_hidden_layers": 40, "layer_types": [LINEAR, LINEAR, LINEAR, FULL] * 10}}
QWEN3_CODER = {"architectures": ["Qwen3MoeForCausalLM"], "num_hidden_layers": 48}


class ConfigsTest(unittest.TestCase):
    def assert_repeats(self, hybrid: dict, base: dict, changed: set[str], campaigns: dict[str, str]) -> None:
        """hybrid is base but for the keys in changed, its flags and its campaigns' names (hybrid's to base's)."""
        self.assertEqual({key for key in {*hybrid, *base} if hybrid.get(key) != base.get(key)},
                         changed | {"model_path", "engine", "campaigns"})
        self.assertEqual({**hybrid["engine"], "server_flags": None}, {**base["engine"], "server_flags": None})
        self.assertEqual(hybrid["engine"]["server_flags"], {"max_running_requests": 256,
                                                            "json_model_override_args": TEXT_ONLY})
        self.assertEqual({campaigns[name]: grid for name, grid in hybrid["campaigns"].items()}, base["campaigns"])

    def test_they_repeat_the_small_models_experiments(self):
        self.assert_repeats(e1_plan.read_config(E1_CONFIG), e1_plan.read_config(), set(),
                            {"qwen35_smoke": "smoke", "qwen35_small": "small", "qwen35_small_graphs": "small_graphs"})
        self.assert_repeats(e2_plan.read_config(E2_CONFIG), e2_plan.read_config(), {"moe_layers"},
                            {"qwen35_smoke": "smoke", "qwen35_full": "full", "qwen35_full_eager": "full_eager"})

    def test_the_running_request_cap_leaves_the_state_slots_the_runs_need(self):
        # SGLang serves at most a fifth of its state slots' requests, and the readback requires the cap unlowered.
        for plan, config_path, campaign in ((e1_plan.plan, E1_CONFIG, "qwen35_small"),
                                            (e2_plan.plan, E2_CONFIG, "qwen35_full")):
            result = plan(yaml.safe_load(config_path.read_text()), campaign)
            for spec in result.engines:
                cap = result.config["engine"]["server_flags"]["max_running_requests"] // spec.attn_dp_size
                decodes = max(getattr(run, "decodes", spec.decodes_per_replica) for run in result.runs[spec.name])
                self.assertGreaterEqual(SLOTS_PER_REQUEST * cap, SLOTS_PER_REQUEST * (decodes + 2), spec.name)

    def test_the_launch_command(self):
        for plan, config_path in ((e1_plan.plan, E1_CONFIG), (e2_plan.plan, E2_CONFIG)):
            result = plan(yaml.safe_load(config_path.read_text()), "qwen35_smoke")
            [spec] = result.engines
            engine_config, platform_config = e2_run.engine_configs(result.config, spec, NODE)
            command, environment = engine.build_server_command(engine_config, platform_config, spec.name, Path("/run"))
            self.assertEqual(command[command.index("--json-model-override-args") + 1], TEXT_ONLY)
            self.assertNotIn("--language-model-only", command)   # refused for this model
            self.assertEqual(command[command.index("--model-path") + 1], "Qwen/Qwen3.5-35B-A3B")
            self.assertEqual(command[command.index("--max-running-requests") + 1], "256")
            self.assertEqual(command[command.index("--chunked-prefill-size") + 1],
                             str(4 * (512 + spec.decodes_per_replica)))
            self.assertEqual(environment["SGLANG_PLUGINS"], "ivsg")


class PrefillGraphsTest(unittest.TestCase):
    """The campaigns that choose which chunk forwards replay a CUDA graph, on both models."""

    def command(self, result, spec) -> list[str]:
        engine_config, platform_config = e2_run.engine_configs(result.config, spec, NODE)
        return engine.build_server_command(engine_config, platform_config, spec.name, Path("/run"))[0]

    def test_e1_captures_the_chunk_forwards_own_sizes(self):
        # P = 2000 and 4000 in chunks of c, plus the 8 decodes that ride along when mixed.
        expected = {"S-D4-mixed-c64-B8": [24, 40, 72], "S-D4-mixed-c512-B8": [424, 472, 520],
                    "S-D4-mixed-c2048-B8": [1960, 2008, 2056], "S-D4-separate-c64": [16, 32, 64],
                    "S-D4-separate-c512": [416, 464, 512], "S-D4-separate-c2048": [1952, 2000, 2048]}
        for config_path, campaign in ((E1_CONFIG, "qwen35_small_graphs"), (e1_plan.DEFAULT_CONFIG, "small_graphs")):
            result = e1_plan.plan(e1_plan.read_config(config_path), campaign)
            self.assertEqual({spec.name for spec in result.engines}, set(expected))
            for spec in result.engines:
                command, sizes = self.command(result, spec), [str(size) for size in expected[spec.name]]
                first = command.index("--cuda-graph-bs-prefill") + 1
                self.assertEqual(command[first:first + len(sizes)], sizes)
                self.assertTrue(len(command) == first + len(sizes) or command[first + len(sizes)].startswith("--"))
                self.assertEqual(max(expected[spec.name]), spec.chunk_budget_per_replica)

    def test_e2_runs_both_arms_without_prefill_graphs(self):
        for config_path, campaign in ((E2_CONFIG, "qwen35_full_eager"), (e2_plan.DEFAULT_CONFIG, "full_eager")):
            result = e2_plan.plan(e2_plan.read_config(config_path), campaign)
            self.assertEqual(len(result.engines), 9)
            for spec in result.engines:
                self.assertIn("--disable-prefill-cuda-graph", self.command(result, spec))

    def test_the_other_campaigns_keep_sglangs_graphs(self):
        for plan, config_path, campaigns in ((e1_plan, E1_CONFIG, ("qwen35_smoke", "qwen35_small")),
                                             (e2_plan, E2_CONFIG, ("qwen35_smoke", "qwen35_full"))):
            for campaign in campaigns:
                result = plan.plan(plan.read_config(config_path), campaign)
                for spec in result.engines:
                    self.assertFalse([token for token in self.command(result, spec) if "cuda-graph" in token])


class SglangTakesTheCommandTest(unittest.TestCase):
    """The launch commands through SGLang's own parser, model config and text-only check, where SGLang imports
    (no GPU needed). The rest of its argument resolution needs one."""

    def setUp(self):
        try:
            from sglang.srt.arg_groups import model_hook
            from sglang.srt.configs.model_config import ModelConfig
            from sglang.srt.server_args import prepare_server_args
        except ImportError as error:
            self.skipTest(f"SGLang does not import: {error}")
        if not hasattr(model_hook, "handle_language_model_only"):
            self.skipTest("not native.yaml's SGLang")
        self.check_text_only, self.model_config = model_hook.handle_language_model_only, ModelConfig.from_server_args
        self.parse = prepare_server_args

    def test_the_model_is_served_text_only(self):
        with tempfile.TemporaryDirectory() as model_dir:
            (Path(model_dir) / "config.json").write_text(json.dumps(
                {**QWEN35, "model_type": "qwen3_5_moe", "vision_config": {"model_type": "qwen3_5_moe"},
                 "text_config": {**QWEN35["text_config"], "model_type": "qwen3_5_moe_text",
                                 "max_position_embeddings": 262144}}))
            for plan, config_path in ((e1_plan.plan, E1_CONFIG), (e2_plan.plan, E2_CONFIG)):
                result = plan(yaml.safe_load(config_path.read_text()), "qwen35_smoke")
                [spec] = result.engines
                engine_config, platform_config = e2_run.engine_configs({**result.config, "model_path": model_dir},
                                                                       spec, NODE)
                command, _ = engine.build_server_command(engine_config, platform_config, spec.name, Path("/run"))
                server_args = self.parse(command[command.index("sglang.launch_server") + 1:])
                self.check_text_only(server_args)   # raises on a flag that SGLang refuses for the model
                model_config = self.model_config(server_args)
                self.assertEqual((model_config.is_multimodal, model_config.model_is_mrope,
                                  model_config.hf_config.language_model_only), (False, False, True))


class ModelChecksTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.snapshot = Path(directory.name)
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = lambda model_path, local_files_only: str(self.snapshot)
        self.mamba = types.ModuleType("mamba")
        self.mamba.MambaComponent = type("MambaComponent", (), {"_try_alloc_mamba_slot": None})
        mamba_path = "sglang.srt.mem_cache.unified_cache.components.mamba"
        parents = [mamba_path.rsplit(".", depth)[0] for depth in range(1, mamba_path.count(".") + 1)]
        modules = mock.patch.dict(sys.modules, {"huggingface_hub": hub, mamba_path: self.mamba,
                                                **{parent: types.ModuleType(parent) for parent in parents}})
        modules.start()
        self.addCleanup(modules.stop)

    def write_config(self, config: dict) -> None:
        (self.snapshot / "config.json").write_text(json.dumps(config))

    def test_e1_and_e2_take_both_kinds_of_models(self):
        for config in (QWEN35, QWEN3_CODER):
            self.write_config(config)
            for launcher in (e1_run.SGLANG, e2_run.SGLANG):
                launcher.check_model("test/model")

    def test_a_hybrid_model_needs_the_native_sglang(self):
        del self.mamba.MambaComponent._try_alloc_mamba_slot   # v0.5.22's component
        self.write_config(QWEN3_CODER)
        e2_run.SGLANG.check_model("test/model")
        self.write_config(QWEN35)
        with self.assertRaisesRegex(AssertionError, "native.yaml"):
            e2_run.SGLANG.check_model("test/model")

    def test_layers_without_a_mock_cache_fail(self):
        self.write_config({"text_config": {"layer_types": [FULL, SLIDING]}})
        with self.assertRaisesRegex(AssertionError, SLIDING):
            e2_run.SGLANG.check_model("test/model")

    def test_the_other_experiments_still_refuse_hybrid_models(self):
        from agentic_prefill.e1b import run as e1b_run
        from agentic_prefill.e3 import run as e3_run
        from agentic_prefill.e4 import run as e4_run
        from agentic_prefill.zgrid import run as zgrid_run
        for module in (e1b_run, e3_run, e4_run, zgrid_run):
            self.write_config(QWEN3_CODER)
            module.SGLANG.check_model("test/model")
            for config in (QWEN35, {"full_attention_interval": 4}):
                self.write_config(config)
                with self.assertRaisesRegex(AssertionError, LINEAR):
                    module.SGLANG.check_model("test/model")


class LayerCountTest(unittest.TestCase):
    def test_the_traces_are_split_by_the_campaigns_own_layer_count(self):
        for own, expected in ({"moe_layers": 40}, 40), ({}, 48):
            with tempfile.TemporaryDirectory() as directory:
                campaign_dir = Path(directory)
                (campaign_dir / "e2.yaml").write_text(yaml.safe_dump({"model_path": "test/model", **own}))
                (campaign_dir / "engine.yaml").write_text((REPOSITORY / "configs" / "engine.yaml").read_text())
                (campaign_dir / "engine-1").mkdir()
                run = {"record": "run", "name": "M32-aligned-r0", "warmup": False}
                (campaign_dir / "engine-1" / "records.jsonl").write_text("\n".join(map(json.dumps, [
                    {"record": "engine", "attn_dp_size": 1}, run,
                    {"record": "profile_window", "run": run["name"], "profile_id": "w"}])))
                with mock.patch.multiple(e2_summarize, read_step_log=mock.Mock(return_value=({}, {})),
                                         summarize_run=mock.Mock(return_value={"run": run["name"]}),
                                         trace_imbalance=mock.Mock(return_value={}), summarize_cells=mock.Mock(return_value=[])):
                    e2_summarize.summarize_campaign(campaign_dir, with_traces=True)
                    self.assertEqual(e2_summarize.trace_imbalance.call_args.args[2], expected)


if __name__ == "__main__":
    unittest.main()
