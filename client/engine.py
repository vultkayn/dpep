"""The running engine of one load, as the client drives it (PLAN §6.1-6.3): the layout of the load's
run directory and the HTTP control calls. Line numbers are SGLang v0.5.22's.

B4 part only. The launch command and the start, readiness, readback and stop of the server come with
the pod stage (OUTLINE.md, client/engine.py). The calls are synchronous: the client makes them only
while none of its requests is being timed.
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

# Subdirectories of an engine load's run directory.
REQUEST_METRICS_SUBDIR = "request_metrics"  # --export-metrics-to-file-dir: SGLang's line per request
TRACES_SUBDIR = "traces"                     # kernel traces, one subdirectory per profile window
PLUGIN_LOGS_SUBDIR = "plugin_logs"           # IVSG_LOG_DIR: ivsg's steplog/ and mock_prefix/ (ivsg.rank_log)


def post_control(server_url: str, path: str, body: dict | None = None, query: dict | None = None) -> None:
    """POST to one of the engine's control endpoints, body as JSON and query as URL parameters.
    Waits for the response; fails (urllib.error.HTTPError) on an error status."""
    url = server_url + path + ("?" + urllib.parse.urlencode(query) if query else "")
    request = urllib.request.Request(url, method="POST", headers={"Content-Type": "application/json"},
                                     data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(request) as response:
        response.read()


def flush_cache(server_url: str, timeout_s: float) -> None:
    """Empty the radix cache once every rank is idle, waiting up to timeout_s seconds for it
    (scheduler_components/flush_wrapper.py:24-62). Fails if a rank stays busy.
    Side effect: also empties the device allocator cache (scheduler.py:5363-5364), so the next eager
    forward allocates its buffers again; flush only where the next forward is not measured."""
    post_control(server_url, "/flush_cache", query={"timeout": timeout_s})


def abort_all_requests(server_url: str) -> None:
    """End every request on every rank (AbortReq.abort_all, scheduler.py:5458-5600). A running request
    returns with finish_reason abort and status 200."""
    post_control(server_url, "/abort_request", body={"rid": "", "abort_all": True})


def start_profile(server_url: str, output_dir: Path, start_forward_ct: int | None, num_steps: int | None,
                  activities: list[str], profile_id: str) -> None:
    """Start a kernel trace on every rank, without stacks or shapes, written under output_dir.

    start_forward_ct, num_steps: the traced forwards, start_forward_ct to start_forward_ct + num_steps - 1.
        A rank that is already past start_forward_ct starts at its next forward instead
        (scheduler_components/profiler_manager.py:143-154), so the caller picks a start no rank has
        launched. The trace is written in forward start_forward_ct + num_steps, before it runs
        (:447-457, called from scheduler.py:4515). Both None: the trace starts at once and lasts until
        stop_profile.
    activities: engine.yaml's profile_activities.
    profile_id: the traces' file name prefix.
    Returns once every rank has accepted the request: the tokenizer waits for all DP ranks
    (tokenizer_control_mixin.py:182-211, 420-424).
    """
    post_control(server_url, "/start_profile", body={
        "output_dir": str(output_dir), "start_step": start_forward_ct, "num_steps": num_steps,
        "activities": activities, "with_stack": False, "record_shapes": False, "profile_id": profile_id})


def stop_profile(server_url: str) -> None:
    """End the trace of a start_profile without num_steps; returns once every rank has written it."""
    post_control(server_url, "/stop_profile")
