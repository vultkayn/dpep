"""A CPU stand-in for the SGLang commands agentic_prefill/native/p1_check.sh (and p2_check.sh, tcpslo_check.sh) runs, for
tests/test_p1_check.py:
    fake_p1_sglang.py server <launch_server flags>       /ready, /generate (streamed or not), /flush_cache, and the
                                                          ATOM delayer's log lines of every TP rank (init, two stats
                                                          lines; balance lines at each streamed request, balancing on);
                                                          with ivsg loaded, its step log (fake_step_log.py), with the
                                                          plans of sarathi-tcp-slo if it has that flag
    fake_p1_sglang.py bench <benchmark.serving flags>    one /generate, then a result line; the abort client sleeps
    fake_p1_sglang.py gsm8k <few_shot_gsm8k flags>       an accuracy line
FAKE_P1_DESYNC_TP (server): a TP rank whose stats lines differ from the others' (a lockstep break).
On SIGTERM the server SIGKILLs itself, as SGLang's launcher does when p1_check.sh stops it: the group's SIGTERM
ends its schedulers first, its subprocess watchdog takes that for a crash, and its SIGQUIT handler kills the tree."""
import argparse
import json
import os
import signal
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fake_step_log import draw_passes, simple_ms, write_step_log


def log_line(tp: int, attn_dp: int, message: str) -> str:
    """A scheduler's log line, prefixed as SGLang's scheduler prefixes it (managers/scheduler.py)."""
    dp = tp // (8 // attn_dp) if attn_dp > 1 else 0
    return f"[2026-12-08 10:00:00 DP{dp} TP{tp} EP{tp} PID{1000 + tp}] {message}"


def delayer_lines(tp_size: int, attn_dp: int, interval: int, desync_tp: int | None = None,
                  wrong_leader_tp: int | None = None, gate: bool = False, fire_cost: int = 7) -> list[str]:
    """The delayer's "initialized" line and stats lines at totals 200 and 400 on every TP rank, as the port logs
    them; or nothing where it is not built (no attention DP, no decode interval)."""
    if attn_dp <= 1 and interval == 0:
        return [log_line(0, attn_dp, "--enable-atom-prefill-delayer has no effect without data-parallel attention")]
    ranks_per_dp = tp_size // attn_dp
    dp_size = attn_dp if attn_dp > 1 else 1
    lines = []
    for tp in range(tp_size):
        leader = tp % ranks_per_dp == 0
        if tp == wrong_leader_tp:
            leader = not leader
        lines.append(log_line(tp, attn_dp, f"ATOMPrefillDelayer initialized: dp_size={dp_size} "
                                           f"dp_rank={tp // ranks_per_dp if dp_size > 1 else 0} is_leader={leader} "
                                           f"max_num_batched_tokens=16384 target_fill=0.9 "
                                           f"cost_gate={gate} admit_policy='interval'"))
    for total in (200, 400):
        for tp in range(tp_size):
            fill = total // 20 + (1 if tp == desync_tp else 0)
            held = total // 10 if interval else 0
            lines.append(log_line(tp, attn_dp, f"[ATOMPrefillDelayer stats] total={total} fire_fill={fill} "
                                               f"fire_stall=3 fire_cost={fire_cost if gate else 0} fire_vacuous=20 hold_decode_interval={held} "
                                               f"hold={total // 2} (hold_rate=50.00%)"))
    return lines


def balance_lines(steps: int, cut: tuple[int, ...], tp_size: int = 8, other_target_tp: int | None = None,
                  other_tokens_tp: int | None = None) -> list[str]:
    """The cost balancing's line on every TP rank at `steps` balanced steps, as the port logs it; cut: how often each
    replica was above the target."""
    ranks_per_dp, lines = tp_size // len(cut), []
    for tp in range(tp_size):
        dp = tp // ranks_per_dp
        tokens = 500 - 100 * cut[dp] // steps + (1 if tp == other_tokens_tp else 0)
        target = "2.9e+07" if tp == other_target_tp else "3.1e+07"
        lines.append(log_line(tp, len(cut), f"[ATOMPrefillDelayer balance] steps={steps} mean_tokens={tokens} own/target "
                                            f"cost=0.912 shrunk={cut[dp]} mean_target={target} (cap 512 tokens)"))
    return lines


class Handler(BaseHTTPRequestHandler):
    balancing = None         # the server's attention-DP size, with cost balancing on
    balanced_steps = 0
    lock = threading.Lock()

    def reply(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"status": "ok"})

    def stream(self, request: dict) -> None:
        """request's output tokens as server-sent events, its context cached up to its last 4096 ids; balance lines
        in which the last replica alone is above the target."""
        with Handler.lock:
            if self.balancing:
                Handler.balanced_steps += 50
                cut = (0,) * (self.balancing - 1) + (Handler.balanced_steps // 2,)
                for line in balance_lines(Handler.balanced_steps, cut):
                    print(line, flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for token in range(1, request["sampling_params"]["max_new_tokens"] + 1):
            event = {"text": "", "meta_info": {"completion_tokens": token, "dp_rank": request["routed_dp_rank"],
                                               "cached_tokens": max(0, len(request["input_ids"]) - 4096)}}
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/generate" and json.loads(body or b"{}").get("stream"):
            self.stream(json.loads(body))
            return
        self.reply({"text": " Paris.", "meta_info": {}} if self.path == "/generate" else {"status": "ok"})

    def log_message(self, *_):
        pass


def server(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--attn-dp-size", type=int, default=1)
    parser.add_argument("--enable-atom-prefill-delayer", action="store_true")
    parser.add_argument("--atom-prefill-delayer-decode-interval", type=int, default=0)
    parser.add_argument("--atom-prefill-delayer-disable-cost-balance", action="store_true")
    parser.add_argument("--atom-prefill-delayer-cost-gate", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--tcp-slo-cost-model", type=Path)
    args, _ = parser.parse_known_args(argv)
    if os.environ["SGLANG_PLUGINS"] == "ivsg":
        assert os.environ["SGLANG_ENABLE_METRICS_DEVICE_TIMER"] == "1"   # the step log needs it
        assert args.tcp_slo_cost_model is None or args.tcp_slo_cost_model.is_file()
        write_step_log(Path(os.environ["IVSG_LOG_DIR"]).parent, draw_passes(150, args.attn_dp_size),
                       predicted_ms=simple_ms if args.tcp_slo_cost_model else None)
    if args.enable_atom_prefill_delayer:
        if args.attn_dp_size > 1 and not args.atom_prefill_delayer_disable_cost_balance:
            Handler.balancing = args.attn_dp_size
        desync = os.environ.get("FAKE_P1_DESYNC_TP")
        for line in delayer_lines(args.tp_size, args.attn_dp_size, args.atom_prefill_delayer_decode_interval,
                                  int(desync) if desync else None,
                                  gate=args.atom_prefill_delayer_cost_gate == "on"
                                  or (args.atom_prefill_delayer_cost_gate == "auto" and bool(Handler.balancing))):
            print(line, flush=True)
    signal.signal(signal.SIGTERM, lambda *_: os.kill(os.getpid(), signal.SIGKILL))
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


def bench(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--output-file", required=True)
    args, _ = parser.parse_known_args(argv)
    if Path(args.output_file).name == "bench_abort.jsonl":
        time.sleep(300)   # killed by the driver
    request = urllib.request.Request(f"http://127.0.0.1:{args.port}/generate", data=b"{}",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.status == 200
    result = {"completed": args.num_prompts, "request_throughput": 1.5, "output_throughput": 321.0,
              "median_ttft_ms": 110.0, "p99_ttft_ms": 520.0, "median_itl_ms": 9.5, "p99_itl_ms": 41.0}
    with open(args.output_file, "a") as file:
        file.write(json.dumps(result) + "\n")
    print(f"Successful requests: {args.num_prompts}")


def gsm8k(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    args, _ = parser.parse_known_args(argv)
    assert Path(args.data_path).is_file()
    print("Accuracy: 0.925\nInvalid: 0.000")


if __name__ == "__main__":
    {"server": server, "bench": bench, "gsm8k": gsm8k}[sys.argv[1]](sys.argv[2:])
