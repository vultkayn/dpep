"""SGLang plugins of the interference validation (PLAN §4): mock KV prefixes (§5).

Registered under the sglang.srt.plugins entry-point group (pyproject.toml) and allowed by
SGLANG_PLUGINS=ivsg (configs/engine.yaml server_env). SGLang calls register_hooks once in every
one of its processes, before any rank is known (v0.5.22 plugins/__init__.py:124-141).

SGLang is imported inside register_hooks only, so the client can import the action names below
without SGLang installed.
"""

# The kv_hints action that carries a request's mock prefix (client/requests.py mock_prefix_hints).
MOCK_PREFIX_ACTION_TYPE = "mock_prefix"
MOCK_PREFIX_ACTION_VERSION = "1"


def register_hooks() -> None:
    """Entry point of the sglang.srt.plugins group: registers the AROUND hook of ivsg.mock_prefix
    on PrefillAdder.add_one_req. It acts only in the scheduler processes, the only callers."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from ivsg import mock_prefix

    HookRegistry.register(mock_prefix.ADD_ONE_REQ_TARGET, mock_prefix.around_add_one_req, HookType.AROUND)
