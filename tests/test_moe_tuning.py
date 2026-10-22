"""client/moe_tuning.py (PLAN §9, PF3): the search space on the platform files' grids and on the shared
memory budget's edge. CPU only; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import unittest
from pathlib import Path

import yaml

from client import moe_tuning

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
A100_MAX_SHARED_BYTES = 166912   # Triton's max_shared_mem on the A100 bring-up pod


def read_grid(platform_name: str) -> dict[str, list[int]]:
    return yaml.safe_load((CONFIGS / f"platform_{platform_name}.yaml").read_text())["moe_tuning_search_space"]


class SearchSpaceTest(unittest.TestCase):
    def test_drops_the_full_grids_configs_that_overflow_an_a100(self):
        configs = moe_tuning.search_space(read_grid("rtx6000"), A100_MAX_SHARED_BYTES)   # P1's: SGLang's full grid
        self.assertEqual(len(configs), 1336)   # of SGLang's 1920
        self.assertTrue(all(moe_tuning.pipeline_buffer_bytes(config) <= A100_MAX_SHARED_BYTES for config in configs))
        self.assertEqual(set(configs[0]), set(read_grid("rtx6000")))
        self.assertEqual(len(moe_tuning.search_space(read_grid("a100"), A100_MAX_SHARED_BYTES)), 264)   # P2's, reduced

    def test_a_config_at_the_budget_is_kept_and_one_byte_over_is_dropped(self):
        grid = {"num_stages": [2], "BLOCK_SIZE_M": [128], "BLOCK_SIZE_K": [128], "BLOCK_SIZE_N": [128],
                "num_warps": [4], "GROUP_SIZE_M": [1]}
        self.assertEqual(moe_tuning.pipeline_buffer_bytes({key: values[0] for key, values in grid.items()}), 65536)
        self.assertEqual(len(moe_tuning.search_space(grid, 65536)), 1)   # the kernel the bring-up compiled at 65536
        self.assertEqual(moe_tuning.search_space(grid, 65535), [])


if __name__ == "__main__":
    unittest.main()
