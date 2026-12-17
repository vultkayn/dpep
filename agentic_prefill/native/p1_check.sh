#!/usr/bin/env bash
# The GPU check of phase 1 of the ATOM PrefillDelayer port (native.yaml's SGLang, --enable-atom-prefill-delayer, the
# interval policy) before phase 2 (DP prefill cost balancing) builds on it: no hang, the DP ranks in lockstep, the
# leader-only all-reduce, the decode interval armed, accuracy unchanged, throughput and latency against no delayer and
# SGLang's own. Engines of the small model (e2.yaml's), one after the other, SGLang alone (the ivsg plugins skipped),
# real expert routing (gsm8k needs it), chunks of 2048 tokens (512 per replica on S-D4):
#   d4-mixed-none     S-D4 (4, 2, 8), --enable-mixed-chunk, no delayer     the reference
#   d4-mixed-sglang   ... --enable-prefill-delayer                         SGLang's delayer
#   d4-mixed-atom     ... --enable-atom-prefill-delayer                    ATOM's, its defaults
#   d4-sep-none       S-D4, separate batching (SGLang's default), no delayer
#   d4-sep-atom-i4    ... ATOM's, --atom-prefill-delayer-decode-interval 4
#   tp8-sep-atom-i4   TP 8 without attention DP, separate, ATOM's with interval 4: the delayer as a TP broadcast
# These ATOM arms run without phase 2's DP prefill cost balancing (--atom-prefill-delayer-disable-cost-balance: the
# pinned build has it, on by default), and so without the cost gate (ATOM's default, --atom-prefill-delayer-cost-gate
# auto: on with balancing). d4-<mixed|sep>-atom-w<N> balances with token weight N; -g<N> runs the gate alone, its costs
# at token weight N (p2_check.sh's arms, which runs this script with ATOM_CHECK=p2).
# S-D4 has attention TP 2, so each DP rank's second TP rank is no leader and adds zeros to the delayer's all-reduce:
# the port's deviation from ATOM, which attention TP 1 leaves untested. The decode interval arms only after a forward
# that decoded nothing, which mixed batching seldom runs: its arms use separate batching. 4 passes is arbitrary: the
# check is that it holds decode passes, not its tuning. Any <d4|tp8>-<mixed|sep>-<none|sglang|atom|atom-i<N>> is an arm,
# ATOM's with -q<ms> after it a limit on the oldest waiting request's age (atom[-i<N>]-q<ms>), and on d4
# atom[-i<N>][-q<ms>]-<w|g><N>. d4-mixed-tcpslo-s<ms>[-r<N>] runs sarathi-tcp-slo in place of a delayer, its TTFT objective
# <ms>, its TBT cap <N> decode-only passes (none without -r): tcpslo_check.sh's arms, which runs this script with
# ATOM_CHECK=tcpslo, chunks of 16384 tokens (4096 per replica, E3's) and the ivsg step log on.
# Each engine runs, with sglang.benchmark.serving (random-ids, 1K-8K prompt tokens, 64-512 output tokens, the same
# requests in every arm, the cache flushed before each):
#   c2     2 requests in flight, fewer than the 4 replicas: ranks without work beside ranks prefilling (32 requests)
#   abort  128 in flight, the client killed after 30 s; then one request must be answered within 120 s
#   c32    32 in flight (192 requests); c128: 128 in flight (512 requests)
#   gsm8k  sglang.test.few_shot_gsm8k, the file's first 200 questions (P1_GSM8K_QUESTIONS=<n>: n of its 1,319;
#          the summary's accuracy tolerance scales with n), 5 shots (grade-school-math's test.jsonl, downloaded once
#          from GitHub into $IV_DATA/native, or IV_GSM8K: a copy of it, its first n lines enough; without either,
#          gsm8k is skipped with a warning)
# A client still running after 20 min is stopped and counted as a hang. ~90 min for the 6 engines (estimate: ~4 min
# per engine start, the first ~10 min more of JIT compiles; ~10 min of clients per engine).
#     bash agentic_prefill/native/p1_check.sh run [--foreground] [<arm>...]   detached unless --foreground; every arm
#                                                                             above by default
#     bash agentic_prefill/native/p1_check.sh summary                         the summary again (also at the end of run)
#     bash agentic_prefill/native/p1_check.sh stop                            the driver, its clients and its server
#     bash agentic_prefill/native/p1_check.sh commands [<arm>...]             each arm's commands, running nothing
# Results in $IV_DATA/native/results/p1_check/: driver-<time>.log, meta.env, summary.txt, and per arm <arm>/ (arm.env,
# status.txt, server.log, server_command.txt, bench_<client>.jsonl and .log, abort_probe.json, gsm8k.log). The same
# `run` resumes: an arm that finished (its DONE file) is skipped, an unfinished one is rerun whole (rm -r its
# directory to rerun a finished one). Type back summary.txt, from "P1 CHECK" to "VERDICT" (agentic_prefill/p1_check.py
# says what each line checks).
set -euo pipefail
source "$(dirname "$0")/env.sh"
SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
CHECK=${ATOM_CHECK:-p1}                            # p2, tcpslo: p2_check.sh's, tcpslo_check.sh's arms, skewed client and
                                                   # results directory
[[ $CHECK == p[12] || $CHECK == tcpslo ]] || { echo "ATOM_CHECK='$CHECK': p1, p2 or tcpslo" >&2; exit 2; }
export ATOM_CHECK=$CHECK                           # the detached driver's, too
COMMAND_NAME=agentic_prefill/native/${CHECK}_check.sh
OUT=$IV_RESULTS/${CHECK}_check
MODEL=$(sed -n 's/^model_path: *\([^ #]*\).*/\1/p' "$IV_REPO/agentic_prefill/e2/e2.yaml")
PORT=${P1_PORT:-30000}
URL=http://127.0.0.1:$PORT
DEFAULT_ARMS=(d4-mixed-none d4-mixed-sglang d4-mixed-atom d4-sep-none d4-sep-atom-i4 tp8-sep-atom-i4)
TOKEN_WEIGHT=5235                                  # p2's: e3.yaml's work_aware token_weight (its comment: the fit)
[ "$CHECK" != p2 ] || DEFAULT_ARMS=(d4-sep-atom "d4-sep-atom-w$TOKEN_WEIGHT"
                                    d4-mixed-atom "d4-mixed-atom-w$TOKEN_WEIGHT"
                                    "d4-sep-atom-i4-q5000-g$TOKEN_WEIGHT")
[ "$CHECK" != tcpslo ] || DEFAULT_ARMS=(d4-mixed-none d4-mixed-tcpslo-s5000 d4-mixed-tcpslo-s5000-r10)
COST_MODEL=$IV_REPO/agentic_prefill/e3/tcp_slo_costs.json   # sarathi-tcp-slo's, E3's
CHUNK_TOKENS=2048                                  # --chunked-prefill-size, over the replicas
[ "$CHECK" != tcpslo ] || CHUNK_TOKENS=16384
LOG_EVERY=200                                      # SGLANG_ATOM_PREFILL_DELAYER_LOG_EVERY: stats every 200 decisions
READY_IDLE_TIMEOUT_S=${P1_READY_IDLE_TIMEOUT_S:-300}  # a start fails once server.log has not grown for this long
                                                    # (user, 2026-12-09): a server stuck before ready
READY_TIMEOUT_S=${P1_READY_TIMEOUT_S:-1800}        # and in any case after this long, even while its log grows: first
                                                    # start's weights, JIT compiles, graph capture (estimate)
CLIENT_TIMEOUT_S=${P1_CLIENT_TIMEOUT_S:-1200}      # a client past this is a hang
ABORT_AFTER_S=${P1_ABORT_AFTER_S:-30}
SETTLE_S=${P1_SETTLE_S:-5}                         # after the killed client, before the probe
GSM8K_URL=https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
GSM8K_DATA=${IV_GSM8K:-$IV_NATIVE/gsm8k_test.jsonl}
GSM8K_QUESTIONS=${P1_GSM8K_QUESTIONS:-200}         # per arm; fewer if the file holds fewer (status.txt: the number run)
# Every engine: configs/engine.yaml's server flags, less the client-side ones (skip_tokenizer_init: these clients send
# text) and the context length (the model's own); the layout, batching and delayer are the arm's.
COMMON=(--model-path "$MODEL" --host 127.0.0.1 --port "$PORT" --tp-size 8 --ep-size 8 --moe-a2a-backend none
        --attention-backend flashinfer --max-running-requests 512 --chunked-prefill-size "$CHUNK_TOKENS")
SERVER_PID=
# This user's processes, by patterns anchored on the command line's start (pgrep -f reads the whole command line, so
# an unanchored pattern also matches a shell, editor or grep that merely mentions it): SGLang's launcher and the
# processes it renames (setproctitle: sglang::scheduler_..., sglang::detokenizer), its clients, this driver, the
# experiments' (E1 to E4, the z-grid).
SGLANG_PROCESSES='^[^ ]*python[0-9.]* -m sglang[.]launch_server( |$)|^sglang::'
CLIENT_PROCESSES='^[^ ]*python[0-9.]* -m (sglang[.](benchmark[.]serving|test[.]few_shot_gsm8k)'
CLIENT_PROCESSES+='|agentic_prefill[.]p2_skew)( |$)'
DRIVER_PROCESS='^bash .*p1_check[.]sh _run( |$)'
EXPERIMENT_PROCESS='^[^ ]*python[0-9.]* -m agentic_prefill[.](e1|e1b|e2|e3|e4|zgrid)[.]run( |$)'

# arm_spec <arm>: sets FLAGS (its launch_server flags after COMMON) and arm.env's values; fails on an unknown arm.
arm_spec() {
    local layout batching delayer option
    IFS=- read -r layout batching delayer <<< "$1"
    FLAGS=()
    case $layout in
        d4)  ATTN_DP=4; LAYOUT=S-D4; FLAGS+=(--attn-dp-size 4 --enable-dp-lm-head --load-balance-method total_tokens) ;;
        tp8) ATTN_DP=1; LAYOUT=TP8 ;;
        *) return 1 ;;
    esac
    case $batching in
        mixed) FLAGS+=(--enable-mixed-chunk) ;;
        sep) ;;
        *) return 1 ;;
    esac
    INTERVAL=0
    BALANCE=off
    GATE=off
    TTFT_MS=
    TBT_RATIO=0
    case $delayer in
        none) ;;
        sglang) FLAGS+=(--enable-prefill-delayer) ;;
        atom | atom-*)
            [[ $delayer =~ ^atom(-i([1-9][0-9]*))?(-q([1-9][0-9]*))?(-([wg])([0-9]+))?$ ]] || return 1
            INTERVAL=${BASH_REMATCH[2]:-0}
            option=${BASH_REMATCH[6]}
            [ -z "$option" ] || [ "$layout" = d4 ] || return 1   # both weigh attention-DP ranks against each other
            FLAGS+=(--enable-atom-prefill-delayer)
            case $option in
                w) BALANCE=${BASH_REMATCH[7]}; GATE=on ;;
                g) GATE=on; FLAGS+=(--atom-prefill-delayer-disable-cost-balance --atom-prefill-delayer-cost-gate on) ;;
                *) FLAGS+=(--atom-prefill-delayer-disable-cost-balance) ;;
            esac
            [ -z "$option" ] || FLAGS+=(--atom-prefill-delayer-balance-token-weight "${BASH_REMATCH[7]}")
            [ -z "${BASH_REMATCH[4]}" ] || FLAGS+=(--atom-prefill-delayer-max-queue-ms "${BASH_REMATCH[4]}")
            [ "$INTERVAL" = 0 ] || FLAGS+=(--atom-prefill-delayer-decode-interval "$INTERVAL") ;;
        tcpslo-*)
            [[ $delayer =~ ^tcpslo-s([1-9][0-9]*)(-r([1-9][0-9]*))?$ ]] || return 1
            [ "$layout-$batching" = d4-mixed ] || return 1   # the cost model's layout; its decodes run in every pass
            TTFT_MS=${BASH_REMATCH[1]}
            TBT_RATIO=${BASH_REMATCH[3]:-0}
            FLAGS+=(--tcp-slo-cost-model "$COST_MODEL" --tcp-slo-ttft-ms "$TTFT_MS" --tcp-slo-tbt-ratio "$TBT_RATIO"
                    --tcp-slo-late-tolerance 0.2) ;;
        *) return 1 ;;
    esac
    BATCHING=$batching
    DELAYER=${delayer%%-*}
}

# bench_argv <arm dir> <client> <concurrency> <prompts> <seed>: sets BENCH, the client's command.
bench_argv() {
    BENCH=(python -m sglang.benchmark.serving --backend sglang --host 127.0.0.1 --port "$PORT" --model "$MODEL"
           --dataset-name random-ids --random-input-len 8192 --random-output-len 512 --random-range-ratio 0.125
           --num-prompts "$4" --max-concurrency "$3" --seed "$5" --flush-cache --disable-tqdm
           --output-file "$1/bench_$2.jsonl")
}

gsm8k_argv() {
    GSM8K=(python -m sglang.test.few_shot_gsm8k --host 127.0.0.1 --port "$PORT" --num-questions "$GSM8K_QUESTIONS"
           --num-shots 5 --parallel 128 --data-path "$GSM8K_DATA")
}

skew_argv() {   # skew_argv <arm dir>: sets SKEW, p2's and tcpslo's client (agentic_prefill/p2_skew.py: what it sends)
    SKEW=(python -m agentic_prefill.p2_skew --url "$URL" --output-file "$1/skew.json"
          --duration-s "${P2_SKEW_S:-90}")
}

server_env() {   # server_env <arm dir>
    SERVER_ENV=(SGLANG_PLUGINS=none                 # an allow-list naming no plugin: ivsg is installed but not loaded
                "SGLANG_MOE_CONFIG_DIR=$IV_MOE_CONFIGS"
                "SGLANG_ATOM_PREFILL_DELAYER_LOG_EVERY=$LOG_EVERY")
    [ "$CHECK" = tcpslo ] || return 0
    # ivsg's step log, which needs the device timer: what each pass ran, beside its plan.
    SERVER_ENV[0]=SGLANG_PLUGINS=ivsg
    SERVER_ENV+=(SGLANG_ENABLE_METRICS_DEVICE_TIMER=1 "IVSG_LOG_DIR=$1/plugin_logs")
}

# Whether the server's launcher still runs (not a zombie awaiting this shell's wait).
server_running() {
    local stat
    [ -n "$SERVER_PID" ] || return 1
    stat=$(ps -o stat= -p "$SERVER_PID" 2> /dev/null) || return 1
    [[ $stat != Z* ]]
}

# Whether any process of the server's process group (its launcher, schedulers, detokenizer) still runs.
server_group_running() {
    ps -eo pgid=,stat= | awk -v group="$SERVER_PID" '$1 == group && $2 !~ /^Z/ {found = 1} END {exit !found}'
}

# start_server <arm dir>: SGLang in a session of its own (so that its whole process group can be stopped), until
# /ready answers; fails if it exits first, or is not ready in time or before its log falls silent.
start_server() {
    local dir=$1 deadline=$((SECONDS + READY_TIMEOUT_S)) log_size=-1 log_grew=$SECONDS size
    server_env "$dir"
    printf '%q ' env "${SERVER_ENV[@]}" python -m sglang.launch_server "${COMMON[@]}" "${FLAGS[@]}" \
        > "$dir/server_command.txt"
    env "${SERVER_ENV[@]}" setsid python -m sglang.launch_server "${COMMON[@]}" "${FLAGS[@]}" \
        >> "$dir/server.log" 2>&1 < /dev/null &
    SERVER_PID=$!
    until curl -sf -o /dev/null --max-time 5 "$URL/ready"; do
        server_running || { echo "   the server exited before it was ready"; return 1; }
        size=$(stat -c %s "$dir/server.log" 2> /dev/null || echo 0)
        [ "$size" = "$log_size" ] || { log_size=$size; log_grew=$SECONDS; }
        [ $((SECONDS - log_grew)) -lt "$READY_IDLE_TIMEOUT_S" ] \
            || { echo "   the server was not ready, its log silent for $READY_IDLE_TIMEOUT_S s"; return 1; }
        [ $SECONDS -lt $deadline ] || { echo "   the server was not ready after $READY_TIMEOUT_S s"; return 1; }
        sleep 5
    done
}

# SIGTERM to the server's process group, SIGKILL after 120 s; then this user's SGLang processes left (the run refuses
# to start beside others), so that the next engine finds its GPUs free.
stop_server() {
    [ -n "$SERVER_PID" ] || return 0
    # Out of bash's job table first: SGLang's launcher SIGKILLs itself at this stop (its subprocess watchdog takes the
    # schedulers' exit on the SIGTERM for a crash, and its SIGQUIT handler kills the whole tree), which bash would
    # report in the log as "line <n>: <pid> Killed". A server that dies before its stop is still reported.
    disown "$SERVER_PID" 2> /dev/null || true
    kill -TERM -- "-$SERVER_PID" 2> /dev/null || true
    local waited=0
    while server_group_running && [ $waited -lt 120 ]; do sleep 2; waited=$((waited + 2)); done
    if server_group_running; then
        echo "   the server still runs after 120 s: SIGKILL"
        kill -KILL -- "-$SERVER_PID" 2> /dev/null || true
        sleep 5
    fi
    wait "$SERVER_PID" 2> /dev/null || true
    if pgrep -u "$USER" -f "$SGLANG_PROCESSES" > /dev/null; then
        echo "   SGLang processes outside its group: SIGKILL"
        pkill -KILL -u "$USER" -f "$SGLANG_PROCESSES" || true
        sleep 5
    fi
    SERVER_PID=
}

step() {   # step <arm dir> <name> <exit status> <start (SECONDS)> <requests>: one line of status.txt, and the log's
    echo "step $2 rc=$3 s=$((SECONDS - $4)) prompts=$5" >> "$1/status.txt"
    echo "   $2: exit $3, $((SECONDS - $4)) s"
}

client() {   # client <arm dir> <client> <concurrency> <prompts> <seed>
    local dir=$1 rc=0 start=$SECONDS
    server_running || { step "$dir" "$2" down "$start" "$4"; return 0; }
    bench_argv "$@"
    timeout -s INT -k 30 "$CLIENT_TIMEOUT_S" "${BENCH[@]}" > "$dir/bench_$2.log" 2>&1 || rc=$?
    step "$dir" "$2" "$rc" "$start" "$4"
}

abort_test() {   # abort_test <arm dir>: a client killed mid-run (its requests aborted), then one request answered
    local dir=$1 rc=0 start=$SECONDS
    server_running || { step "$dir" abort_probe down "$start" 1; return 0; }
    bench_argv "$dir" abort 128 256 3
    # In a group whose stderr is the client's log: GNU timeout -s KILL kills itself too, which bash reports as
    # "line <n>: <pid> Killed" on its stderr at that moment, the log's end then instead of the driver's.
    { timeout -s KILL "$ABORT_AFTER_S" "${BENCH[@]}" || true; } > "$dir/bench_abort.log" 2>&1
    sleep "$SETTLE_S"
    curl -sf --max-time 120 -H 'Content-Type: application/json' "$URL/generate" \
        -d '{"text": "The capital of France is", "sampling_params": {"max_new_tokens": 8, "temperature": 0}}' \
        > "$dir/abort_probe.json" 2>&1 || rc=$?
    step "$dir" abort_probe "$rc" "$start" 1
}

skew() {   # skew <arm dir>: the skewed client, and the part of server.log it covers (skew_window.txt, in bytes)
    local dir=$1 rc=0 start=$SECONDS from
    server_running || { step "$dir" skew down "$start" 0; return 0; }
    skew_argv "$dir"
    from=$(stat -c %s "$dir/server.log")
    timeout -s INT -k 30 "$CLIENT_TIMEOUT_S" "${SKEW[@]}" > "$dir/skew.log" 2>&1 || rc=$?
    echo "$from $(stat -c %s "$dir/server.log")" > "$dir/skew_window.txt"
    step "$dir" skew "$rc" "$start" 0
}

gsm8k() {   # gsm8k <arm dir>: from the arm's directory, where few_shot_gsm8k dumps its outputs
    local dir=$1 rc=0 start=$SECONDS questions
    server_running || { step "$dir" gsm8k down "$start" "$GSM8K_QUESTIONS"; return 0; }
    [ -s "$GSM8K_DATA" ] || { step "$dir" gsm8k nodata "$start" "$GSM8K_QUESTIONS"; return 0; }
    # few_shot_gsm8k asks the file's first n questions, all of them if it holds fewer: the number run, for the summary
    questions=$(grep -c '[^[:space:]]' "$GSM8K_DATA" || true)
    [ "$questions" -lt "$GSM8K_QUESTIONS" ] || questions=$GSM8K_QUESTIONS
    gsm8k_argv
    (cd "$dir" && timeout -s INT -k 30 900 "${GSM8K[@]}") > "$dir/gsm8k.log" 2>&1 || rc=$?
    step "$dir" gsm8k "$rc" "$start" "$questions"
}

run_arm() {
    local arm=$1 dir=$OUT/$1 start=$SECONDS what
    if [ -e "$dir/DONE" ]; then echo "== $arm: finished before, skipped"; return 0; fi
    arm_spec "$arm"
    rm -rf -- "${OUT:?}/${arm:?}"   # unfinished: rerun whole (the clients append to their outputs)
    mkdir -p "$dir"
    printf '%s\n' "ARM=$arm" "LAYOUT=$LAYOUT" "TP_SIZE=8" "ATTN_DP_SIZE=$ATTN_DP" "BATCHING=$BATCHING" \
        "DELAYER=$DELAYER" "DECODE_INTERVAL=$INTERVAL" "BALANCE=$BALANCE" "GATE=$GATE" "CHECK=$CHECK" "LOG_EVERY=$LOG_EVERY" \
        "GSM8K_QUESTIONS=$GSM8K_QUESTIONS" "TTFT_MS=$TTFT_MS" "TBT_RATIO=$TBT_RATIO" \
        > "$dir/arm.env"
    what="$LAYOUT, $BATCHING batching, delayer $DELAYER"
    [ "$INTERVAL" = 0 ] || what+=", decode interval $INTERVAL"
    [ "$BALANCE" = off ] || what+=", cost balancing w $BALANCE"
    [ "$GATE" = off ] || what+=", cost gate"
    [ -z "$TTFT_MS" ] || what+=", TTFT objective $TTFT_MS ms, TBT cap $TBT_RATIO (0: none)"
    echo "== $arm ($what): engine start $(date +%T), log $dir/server.log"
    if ! start_server "$dir"; then
        step "$dir" server_start 1 "$start" 0
        echo "   server.log's last lines:"; tail -n 20 "$dir/server.log" | sed 's/^/   | /'
        stop_server
        return 0   # no DONE: the next run retries it
    fi
    step "$dir" server_start 0 "$start" 0
    client "$dir" c2 2 32 1
    abort_test "$dir"
    client "$dir" c32 32 192 2
    client "$dir" c128 128 512 4
    [ "$CHECK" = p1 ] || skew "$dir"
    gsm8k "$dir"
    if server_running; then echo "server_alive yes" >> "$dir/status.txt"; else
        echo "server_alive no" >> "$dir/status.txt"; echo "   the server is no longer running"; fi
    stop_server
    touch "$dir/DONE"
    command -v nvidia-smi > /dev/null && echo "   GPU memory used (MiB): $(nvidia-smi --query-gpu=memory.used \
        --format=csv,noheader,nounits | tr '\n' ' ')"
    return 0
}

check_arms() {
    local arm
    for arm in "$@"; do
        arm_spec "$arm" || { echo "unknown arm '$arm': <d4|tp8>-<mixed|sep>-<none|sglang|atom[-i<N>][-q<ms>]>," \
                                     "d4-<mixed|sep>-atom[-i<N>][-q<ms>]-<w|g><N>, d4-mixed-tcpslo-s<ms>[-r<N>]" >&2
                              exit 2; }
    done
    [[ $GSM8K_QUESTIONS =~ ^[1-9][0-9]*$ ]] \
        || { echo "P1_GSM8K_QUESTIONS='$GSM8K_QUESTIONS': a number of questions, 1 or more" >&2; exit 2; }
}

check_build() {   # fails if $OUT holds finished arms of another SGLang build, which `run` would skip and compare
    local measured
    [ -f "$OUT/meta.env" ] && compgen -G "$OUT/*/DONE" > /dev/null || return 0
    measured=$(sed -n 's/^SGLANG_COMMIT=//p' "$OUT/meta.env")
    [ "$measured" = "$IV_SGLANG_COMMIT" ] && return 0
    echo "$OUT holds finished arms of SGLang ${measured:-?}, not the pinned $IV_SGLANG_COMMIT: move it away first" >&2
    exit 1
}

summarize() {
    (cd "$IV_REPO" && python -m agentic_prefill.p1_check "$OUT")
}

main_run() {   # the driver: every arm, then the summary
    local arm
    trap stop_server EXIT
    trap 'echo "stopped by a signal"; exit 143' TERM INT
    activate_runtime
    mkdir -p "$OUT"
    printf '%s\n' "CHECK=$CHECK" "SGLANG_VERSION=$(installed_sglang_version)" "SGLANG_COMMIT=$IV_SGLANG_COMMIT" \
        "MODEL=$MODEL" "CHECKOUT=$(git -C "$IV_REPO" rev-parse --short HEAD 2> /dev/null || echo unknown)" > "$OUT/meta.env"
    if [ ! -s "$GSM8K_DATA" ]; then
        echo "== gsm8k's questions: $GSM8K_URL -> $GSM8K_DATA"
        if with_proxy curl -sfL --max-time 120 -o "$GSM8K_DATA.part" "$GSM8K_URL"; then
            mv "$GSM8K_DATA.part" "$GSM8K_DATA"
        else rm -f "$GSM8K_DATA.part"
             echo "   not downloaded: gsm8k skipped (IV_GSM8K=<a copy of that test.jsonl> to run it)"; fi
    fi
    # Each pattern alone: one ls of both fails whenever either matches nothing (the config is in configs/triton_<v>/).
    compgen -G "$IV_MOE_CONFIGS/configs/*/*.json" > /dev/null \
        || compgen -G "$IV_MOE_CONFIGS/configs/*.json" > /dev/null \
        || echo "== warning: no tuned MoE config in $IV_MOE_CONFIGS (04_tune_moe.sh); the MoE runs on SGLang's default"
    for arm in "$@"; do run_arm "$arm"; done
    echo "== all arms ran $(date +%T)"
    summarize
}

ACTION=${1:-}
[ $# -gt 0 ] && shift
case $ACTION in
    run)
        FOREGROUND=0
        if [ "${1:-}" = --foreground ]; then FOREGROUND=1; shift; fi
        [ $# -gt 0 ] || set -- "${DEFAULT_ARMS[@]}"
        check_arms "$@"
        require_pinned_sglang
        check_build
        # Only this user's processes: the host may run others'.
        if pgrep -u "$USER" -f "$DRIVER_PROCESS|$EXPERIMENT_PROCESS" > /dev/null; then
            echo "a GPU check or an experiment's driver of yours is already running: stop it first"; exit 1
        fi
        if pgrep -u "$USER" -f "$SGLANG_PROCESSES" > /dev/null; then
            echo "an SGLang server of yours is already running (MoE tuning? an old run?): stop it first"; exit 1
        fi
        command -v curl > /dev/null || { echo "curl is needed"; exit 1; }
        mkdir -p "$OUT"
        LOG=$OUT/driver-$(date +%Y%m%d_%H%M%S).log
        echo "${CHECK^^} check: arms $*"
        if [ $FOREGROUND = 1 ]; then
            bash "$SCRIPT" _run "$@" 2>&1 | tee -a "$LOG"
            exit "${PIPESTATUS[0]}"
        fi
        setsid nohup bash "$SCRIPT" _run "$@" >> "$LOG" 2>&1 < /dev/null &
        echo "started (driver pid $!). Follow it (Ctrl-C leaves it running):"
        echo "    tail -f $LOG"
        echo "Stop it: bash $COMMAND_NAME stop"
        echo "It ends with the summary, also in $OUT/summary.txt"
        echo "(again: bash $COMMAND_NAME summary)"
        ;;
    _run)
        main_run "$@"
        ;;
    summary)
        activate_runtime
        summarize
        ;;
    stop)
        if pkill -TERM -u "$USER" -f "$DRIVER_PROCESS"; then echo "SIGTERM sent to the check's driver"
        else echo "no GPU check running"; fi
        # Its clients, so that it reaches its trap now (it stops its server there).
        pkill -INT -u "$USER" -f "$CLIENT_PROCESSES" || true
        PATTERN="$DRIVER_PROCESS|$SGLANG_PROCESSES"
        for _ in $(seq 36); do
            pgrep -u "$USER" -f "$PATTERN" > /dev/null || break
            sleep 5
        done
        if pgrep -u "$USER" -f "$PATTERN" > /dev/null; then
            echo "still running after 180 s: SIGKILL"
            pkill -KILL -u "$USER" -f "$PATTERN" || true
            sleep 5
        fi
        command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=index,memory.used --format=csv
        exit 0
        ;;
    commands)
        [ $# -gt 0 ] || set -- "${DEFAULT_ARMS[@]}"
        check_arms "$@"
        for arm in "$@"; do
            arm_spec "$arm"
            server_env "$OUT/$arm"
            echo "# $arm"
            printf '%q ' env "${SERVER_ENV[@]}" python -m sglang.launch_server "${COMMON[@]}" "${FLAGS[@]}"; echo
        done
        echo "# the clients of every arm (<dir>: its results directory)"
        for spec in "c2 2 32 1" "abort 128 256 3" "c32 32 192 2" "c128 128 512 4"; do
            read -r name concurrency prompts seed <<< "$spec"
            bench_argv "<dir>" "$name" "$concurrency" "$prompts" "$seed"
            printf '%q ' "${BENCH[@]}"; echo
        done
        if [ "$CHECK" != p1 ]; then skew_argv "<dir>"; printf '%q ' "${SKEW[@]}"; echo; fi
        gsm8k_argv
        printf '%q ' "${GSM8K[@]}"; echo
        ;;
    *)
        sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
        exit 2
        ;;
esac
