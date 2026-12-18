"""The engine of one load (PLAN §6.1-6.3, PF4): its launch command, start, readiness and stop, the
layout of its run directory, and the HTTP control calls. Line numbers are SGLang v0.5.22's.

The control calls are synchronous; a caller that times requests meanwhile (the replay's sampled
profile windows) makes them in a thread.
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Subdirectories of an engine load's run directory.
TRACES_SUBDIR = "traces"                     # kernel traces, one subdirectory per profile window
PLUGIN_LOGS_SUBDIR = "plugin_logs"           # IVSG_LOG_DIR: ivsg's steplog/ and mock_prefix/ (ivsg.rank_log)
# The server's --admin-api-key, which every control call sends. SGLang after v0.5.22 refuses /start_profile and
# /stop_profile (403) to a server without one (utils/auth_levels.json, admin_force); with one, /flush_cache and
# /abort_request (admin_optional) require it too, and /generate stays open. Not a secret: the server listens on
# 127.0.0.1 alone (engine.yaml server_url).
ADMIN_API_KEY = "ivsg-local-admin"


def post_control(server_url: str, path: str, body: dict | None = None, query: dict | None = None) -> None:
    """POST to one of the engine's control endpoints, body as JSON and query as URL parameters, with the admin
    key. Waits for the response; fails (urllib.error.HTTPError) on an error status."""
    url = server_url + path + ("?" + urllib.parse.urlencode(query) if query else "")
    request = urllib.request.Request(url, method="POST", headers={"Content-Type": "application/json",
                                                                  "Authorization": f"Bearer {ADMIN_API_KEY}"},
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


def build_server_command(engine_config: dict, platform_config: dict, load_name: str,
                         run_dir: Path) -> tuple[list[str], dict[str, str]]:
    """The launch_server argv and environment of one engine load.

    Flags, later ones winning: the model, host and port of engine.yaml, the admin key (ADMIN_API_KEY),
    engine.yaml's server_flags, the platform's server_flags (the bring-up's
    single rank), the load's overrides; then the platform's KV pool per rank (--max-total-tokens, which
    caps each rank's own capacity, mem_cache/kv_cache_configurator.py:2777) and its
    mem_fraction_static if set, unless the load sets pin_kv_pool: false. A flag set to true is passed
    bare, one set to false is left out (both kinds are store_true flags), one set to a list is passed
    with its values as separate arguments.
    Environment: this process's, engine.yaml's server_env, the platform's tuned MoE configs
    (SGLANG_MOE_CONFIG_DIR), the run directory's trace and plugin-log directories, and the admission
    gates' directory (IVSG_GATE_DIR, engine.yaml admission_gate_dir).
    """
    load_flags = {name: value for name, value in engine_config["loads"][load_name].items() if name != "pin_kv_pool"}
    server_url = urllib.parse.urlsplit(engine_config["server_url"])
    flags = {"model_path": engine_config["model_path"], "host": server_url.hostname, "port": server_url.port,
             "admin_api_key": ADMIN_API_KEY,
             **engine_config["server_flags"], **platform_config["server_flags"], **load_flags}
    if pins_kv_pool(engine_config, load_name):
        flags["max_total_tokens"] = platform_config["kv_pool_tokens"]
        if platform_config["mem_fraction_static"] is not None:
            flags["mem_fraction_static"] = platform_config["mem_fraction_static"]
    command = [sys.executable, "-m", "sglang.launch_server"]
    for name, value in flags.items():
        if value is not False:
            command += ["--" + name.replace("_", "-")] + (
                [] if value is True else [str(item) for item in value] if isinstance(value, list) else [str(value)])
    environment = {**os.environ, **engine_config["server_env"],
                   "SGLANG_MOE_CONFIG_DIR": platform_config["moe_config_dir"],
                   "SGLANG_TORCH_PROFILER_DIR": str(run_dir / TRACES_SUBDIR),
                   "IVSG_LOG_DIR": str(run_dir / PLUGIN_LOGS_SUBDIR),
                   "IVSG_GATE_DIR": engine_config["admission_gate_dir"]}
    return command, environment


def pins_kv_pool(engine_config: dict, load_name: str) -> bool:
    """Whether the load runs on the platform's pinned KV pool: all but those setting pin_kv_pool: false."""
    return engine_config["loads"][load_name].get("pin_kv_pool", True)


def start_server(command: list[str], environment: dict[str, str], log_path: Path) -> subprocess.Popen:
    """Start the server in a process group of its own, its output appended to log_path (created with
    its directory). Returns the launcher's process; stop_server ends the whole group."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_file:
        return subprocess.Popen(command, env=environment, stdout=log_file, stderr=subprocess.STDOUT,
                                start_new_session=True)


def wait_until_ready(server_url: str, process: subprocess.Popen, timeout_s: float, poll_s: float,
                     log_path: Path | None = None, idle_timeout_s: float | None = None) -> None:
    """Poll /ready every poll_s seconds until it answers 200: weights loaded, graphs captured and the
    warm-up request done. Never /health, which injects a request into the scheduler. Fails if the
    server process exits first, after timeout_s seconds, or once its log (log_path) has not grown for
    idle_timeout_s seconds: a server stuck before ready, whereas a first boot's weight load, JIT compiles and
    graph captures keep logging. A failure names /ready's last answer."""
    started = time.monotonic()
    log_size, log_grew = -1, started
    answer = "none yet"
    while True:
        assert process.poll() is None, ("server exited before it was ready", process.returncode)
        try:
            with urllib.request.urlopen(server_url + "/ready", timeout=poll_s) as response:
                if response.status == 200:
                    return
                answer = f"HTTP {response.status}"
        except urllib.error.HTTPError as error:   # 503 while starting
            answer = f"HTTP {error.code}"
        except (urllib.error.URLError, ConnectionError, TimeoutError) as error:   # not listening yet
            answer = f"{type(error).__name__}: {getattr(error, 'reason', error)}"
        now = time.monotonic()
        if log_path is not None:
            size = log_path.stat().st_size if log_path.exists() else 0
            if size != log_size:
                log_size, log_grew = size, now
        assert idle_timeout_s is None or now - log_grew < idle_timeout_s, \
            f"server not ready, its log silent for {idle_timeout_s:.0f} s (last /ready answer: {answer})"
        assert now - started < timeout_s, f"server not ready after {timeout_s} s (last /ready answer: {answer})"
        time.sleep(poll_s)


def read_server_info(server_url: str) -> dict:
    """/server_info: the resolved server arguments, the launch command, the scheduler's startup info
    (max_total_num_tokens), the version, and internal_states, one per attention-DP rank (its token
    capacity under memory_usage, its effective_max_running_requests_per_dp;
    scheduler_components/internal_state.py:45-80)."""
    with urllib.request.urlopen(server_url + "/server_info") as response:
        return json.loads(response.read())


def stop_server(process: subprocess.Popen, timeout_s: float, poll_s: float) -> None:
    """End the server's process group: SIGTERM, then SIGKILL if a process of the group still runs after
    timeout_s seconds, checked every poll_s seconds. Returns once none runs, so that the next load finds
    the GPUs free: at once if the server had already exited, as one that refuses its arguments does."""
    signal_group(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout_s
    while process.poll() is None or running_group_members(process.pid):
        if time.monotonic() > deadline:
            signal_group(process.pid, signal.SIGKILL)
        time.sleep(poll_s)


def signal_group(process_group: int, signal_number: int) -> None:
    """Send the signal to the group, if it still has a process."""
    try:
        os.killpg(process_group, signal_number)
    except ProcessLookupError:
        pass


def running_group_members(process_group: int) -> list[int]:
    """The pids of the group's processes that are not zombies. Read from /proc rather than with
    killpg(group, 0), which zombies also pass: a container's init may never reap the server's
    orphaned children."""
    members = []
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            # pid (comm) state ppid pgrp ...; comm may hold spaces and parentheses.
            state, _, pgrp = stat_path.read_text().rpartition(")")[2].split()[:3]
        except FileNotFoundError:   # exited meanwhile
            continue
        if int(pgrp) == process_group and state != "Z":
            members.append(int(stat_path.parent.name))
    return members
