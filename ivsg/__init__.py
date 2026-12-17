"""SGLang plugins of the interference validation (PLAN §4): mock KV prefixes (§5), admission gates
(§6.2) and forward gates (agentic_prefill/e2), the step log (§7.1), the load balancer's picks (§7.4) and the
prefill server's log under disaggregation (agentic_prefill/e4).

Registered under the sglang.srt.plugins entry-point group (pyproject.toml) and allowed by
SGLANG_PLUGINS=ivsg (configs/engine.yaml server_env). SGLang calls register_hooks once in every
one of its processes, before any rank is known (v0.5.22 plugins/__init__.py:124-141).

SGLang is imported inside register_hooks only, so the client can import the action names below
without SGLang installed.
"""

# The kv_hints actions of client/requests.py request_kv_hints: a request's mock prefix, the admission
# gate that holds it until the client releases it, and the forward gate that holds it until its rank builds
# a given forward.
MOCK_PREFIX_ACTION_TYPE = "mock_prefix"
MOCK_PREFIX_ACTION_VERSION = "1"
ADMISSION_GATE_ACTION_TYPE = "admission_gate"
ADMISSION_GATE_ACTION_VERSION = "1"
FORWARD_GATE_ACTION_TYPE = "forward_gate"
FORWARD_GATE_ACTION_VERSION = "1"


def register_hooks() -> None:
    """Entry point of the sglang.srt.plugins group: registers the AROUND hook of ivsg.mock_prefix
    on PrefillAdder.add_one_req (which asks ivsg.admission_gate and ivsg.forward_gate first), the hooks of
    ivsg.steplog and ivsg.pd_log, and the AROUND hook of ivsg.dispatch_log on
    DataParallelController.total_tokens_scheduler; on a build with the port of ATOM's delayer, ivsg.steplog's hooks
    on it too, and on one with sarathi-tcp-slo, ivsg.steplog's and ivsg.mock_prefix's on it (SGLang would log an error
    for a target it lacks). Each acts only in the processes that call its target: the schedulers, or the DP
    controller."""
    import importlib.util

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from ivsg import dispatch_log, mock_prefix, pd_log, steplog

    HookRegistry.register(mock_prefix.ADD_ONE_REQ_TARGET, mock_prefix.around_add_one_req, HookType.AROUND)
    HookRegistry.register(dispatch_log.TOTAL_TOKENS_SCHEDULER_TARGET, dispatch_log.around_total_tokens_scheduler,
                          HookType.AROUND)
    for target, hook in steplog.AROUND_HOOKS.items():
        HookRegistry.register(target, hook, HookType.AROUND)
    for target, hook in [*steplog.AFTER_HOOKS.items(), *pd_log.AFTER_HOOKS.items()]:
        HookRegistry.register(target, hook, HookType.AFTER)
    if importlib.util.find_spec(steplog.ATOM_DELAYER_MODULE) is not None:
        for target, hook in steplog.ATOM_AFTER_HOOKS.items():
            HookRegistry.register(target, hook, HookType.AFTER)
    if importlib.util.find_spec(steplog.TCP_SLO_MODULE) is not None:
        HookRegistry.register(mock_prefix.CACHED_PREFIX_TARGET, mock_prefix.around_cached_prefix, HookType.AROUND)
        for target, hook in steplog.TCP_SLO_AROUND_HOOKS.items():
            HookRegistry.register(target, hook, HookType.AROUND)
