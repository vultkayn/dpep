#!/usr/bin/env bash
# The weekend's runs, one detached sequence on the node from this one checkout (agentic_prefill/README.md, "The
# weekend"; user, 2026-12-18): E3's sweep and load_sweep with sarathi-tcp-slo, E4's repeat, E2 and E3 on Qwen3.5-35B, E1,
# E2 and E3 on Qwen3.5-122B. agentic_prefill/weekend.py has the steps of each grid:
#   full        everything, in the user's order (~127 h)
#   cut         ~60-64 h: no E3 small, the 122B on L-D4 only, sweep at c = 512 only
#   cut-first   cut, then what full adds to it: stopped at any time, the most useful runs are done
# First, in this shell, so that a failure shows before you leave: the install of native.yaml's SGLang if the venv holds
# another, the plans and loads of every step, the models on disk, the room on it, and the results that cannot be resumed
# (measured on another build, at other loads), renamed <dir>-set-aside-<time>, none deleted; load_sweep's are refused
# instead. Then detached:
#   1. the checks. p2_check on atom and work_aware: an arm that does not pass is left out of E3, on every model.
#      tcpslo_check and smoke_tcp_slo: sarathi-tcp-slo is left out of E3 if one fails; if its cost model is more than 10% off
#      the node's pass times, it is corrected by the factors of the smoke run (tcp_slo_log.py scale) and the smoke runs again;
#   2. each other model's smoke campaigns. An experiment whose smoke has no finished run is skipped on that model; E3 runs
#      without the policies whose smoke run failed. The 122B's wait for its weights if they are still downloading;
#   3. the steps. Whatever fails, the next one runs. Each campaign's summary and figures follow it.
# Every finished run is kept: the same command resumes, a step with nothing left is skipped, and cut then full never
# measures a run twice.
#     bash agentic_prefill/native/weekend.sh plan [--grid full|cut|cut-first] [<step>...]   the steps and their hours; runs nothing
#     bash agentic_prefill/native/weekend.sh run  [--grid ...] [--hours <h>] [--foreground] [<step>...]
#     bash agentic_prefill/native/weekend.sh stop     the sequence, then the step it is in and its server
# --hours: stops the campaign that runs after that many hours and ends with the summaries; none without it.
# <step>: <experiment>:<campaign>, e.g. e3:load_sweep, in place of a grid's.
# Results where each step puts them, and in $IV_DATA/native/results/weekend/<time>/: report.txt, log.txt, <step>.txt.
set -uo pipefail
NATIVE=$(cd "$(dirname "$0")" && pwd)
SCRIPT=$NATIVE/$(basename "$0")
source "$NATIVE/env.sh"
source "$NATIVE/sequence.sh"
P2_ARMS=(d4-sep-atom-i4-q5000-g5235 d4-sep-atom-i4-q5000-w5235)   # E3's atom and work_aware
QWEN122=Qwen/Qwen3.5-122B-A10B
REFIT=$IV_RESULTS/e3/tcp_slo_costs_refit.json
MIN_FREE_GB=${WEEKEND_MIN_FREE_GB:-60}   # for the results and traces; the 122B's weights take 250 more while they download
DROPPED=()        # E3's alignments without a passed check
declare -A BLOCKED=()    # <experiment>:<model prefix> without a finished smoke run
declare -A DROPPED_ON=() # <model prefix>: the alignments whose smoke failed

ask() { (activate_runtime; cd "$IV_REPO" && python -m agentic_prefill.weekend "$@"); }

downloaded() {   # downloaded <model>: every shard of its index is on disk
    (activate_runtime; python - "$1" 2> /dev/null <<'PYTHON'
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
path = Path(snapshot_download(sys.argv[1], local_files_only=True))
shards = set(json.loads((path / "model.safetensors.index.json").read_text())["weight_map"].values())
sys.exit(0 if all((path / shard).exists() for shard in shards) else 1)
PYTHON
    )
}

free_gb() { df -BG --output=avail "$IV_DATA" | tail -n 1 | tr -dc 0-9; }

expired() { [ -n "$DEADLINE" ] && [ "$(date +%s)" -ge "$DEADLINE" ]; }

model_of() {   # the prefix of a step's campaign that names its model: qwen35, qwen122, coder
    case ${1#*:} in qwen35_*) echo qwen35 ;; qwen122_*) echo qwen122 ;; *) echo coder ;; esac
}

finished_runs() { grep -c '"status": "finished"' "$1/steps.jsonl" 2> /dev/null; }

# campaign <step>: its driver, then its summary and figures; returns the driver's status.
campaign() {
    local step=$1 experiment=${1%%:*} name=${1#*:} file status=0 config model arguments=()
    name=${name%@cut}
    file=${step//:/_}
    model=$(model_of "$step")
    arguments=(config "$step" --results "$IV_RESULTS" --output "$RUN/$file.yaml")
    local drop=(${DROPPED[@]+"${DROPPED[@]}"} ${DROPPED_ON[$model]:-})
    [ ${#drop[@]} = 0 ] || arguments+=(--drop "${drop[@]}")
    [ "$model" != coder ] || [ ! -f "$REFIT" ] || arguments+=(--costs "$REFIT")
    config=$(ask "${arguments[@]}") || { note "$step: no config: $config"; return 1; }
    local options=(--config "$config")
    [ "$step" != e3:load_sweep ] || options+=(--accept-other-build)
    step "$file" bash "$NATIVE/${experiment}_run.sh" "$name" "${options[@]}" --foreground || status=$?
    note_counts "$name" "$file"
    note "    $(free_gb) GB free"
    local summarized=("$name") figures=(figures.sh "$experiment" "$name")
    [ "$step" != e4:repeat ] || [ ! -f "$IV_RESULTS/e4/small/steps.jsonl" ] || summarized=(small repeat)
    [ "$experiment" != e4 ] || figures=(figures.sh e4 "${summarized[@]}")
    [ "$experiment" != e3 ] || figures=(e3_figures.sh "$name")
    bash "$NATIVE/${experiment}_summarize.sh" "${summarized[@]}" > "$RUN/summarize_$file.txt" 2>&1 \
        && note "    summary: $IV_RESULTS/$experiment/${summarized[0]}/summary.txt" \
        || note "    its summary FAILED: $RUN/summarize_$file.txt"
    case $name in *smoke*) return $status ;; esac
    bash "$NATIVE/${figures[0]}" "${figures[@]:1}" > "$RUN/figures_$file.txt" 2>&1 \
        || note "    no figures: $(grep . "$RUN/figures_$file.txt" | tail -n 1)"
    return $status
}

drop() { DROPPED+=("$1"); note "    !! $1 is left out of E3: $2"; }

# gpu_check <p2_check|tcpslo_check> [<arm>...]: the check; notes its verdict and failures, which its exit status does not tell.
gpu_check() {
    local name=$1 verdict
    shift
    step "$name" bash "$NATIVE/$name.sh" run --foreground "$@"
    verdict=$(grep '^VERDICT' "$IV_RESULTS/$name/summary.txt" 2> /dev/null)
    grep -E '^(FAIL|WARN) ' "$IV_RESULTS/$name/summary.txt" 2> /dev/null | sed 's/^/    /' | tee -a "$REPORT"
    note "    $name ${verdict:-VERDICT: none}"
    [[ $verdict == "VERDICT: PASSED"* ]]
}

smoke_tcp_slo() {   # sarathi-tcp-slo's smoke, and again with the cost model corrected if it is off
    local outcome
    if ! campaign e3:smoke_tcp_slo; then drop tcp_slo "its smoke did not finish"; return; fi
    [ ! -f "$REFIT" ] || { note "    cost model: $REFIT, corrected before"; return; }
    outcome=$(ask refit "$IV_RESULTS/e3/smoke_tcp_slo/plans.txt" "$REFIT") || outcome="not read"
    case $outcome in
        kept) note "    cost model: within 10% of the node's pass times, kept" ;;
        refit)
            note "    cost model: more than 10% off; corrected: $REFIT ($(grep -h -o 'refit: .*' "$IV_RESULTS/e3/smoke_tcp_slo/plans.txt" | tail -n 1))"
            campaign e3:smoke_tcp_slo_refit || { drop tcp_slo "its smoke with the corrected costs did not finish"; return; }
            grep -h 'WARN costs' "$IV_RESULTS/e3/smoke_tcp_slo_refit/plans.txt" | sed 's/^/    !! still off, run all the same: /' \
                | tee -a "$REPORT" ;;
        *) note "    !! cost model: more than 10% off and no correction ($outcome): run as it is" ;;
    esac
}

tune() {   # $1's fused MoE at EP 8, unless it is tuned or has runs already: all of a model's runs have the same config
    local model=$1 config=$2
    compgen -G "$IV_MOE_CONFIGS/$config,*" > /dev/null || step "tune_$config" bash "$NATIVE/04_tune_moe.sh" "$model"
}

gate() {   # gate <a check or smoke step of weekend.py gates>
    local step=$1 model failed
    model=$(model_of "$step")
    case $step in
        p2_check)
            gpu_check p2_check "${P2_ARMS[@]}" && return
            grep -q '^FAIL .*-g5235' "$IV_RESULTS/p2_check/summary.txt" 2> /dev/null && drop atom "p2_check failed"
            grep -q '^FAIL .*-w5235' "$IV_RESULTS/p2_check/summary.txt" 2> /dev/null && drop work_aware "p2_check failed"
            [ ${#DROPPED[@]} -gt 0 ] || { drop atom "p2_check has no verdict"; drop work_aware "p2_check has no verdict"; } ;;
        tcpslo_check) gpu_check tcpslo_check || drop tcp_slo "tcpslo_check did not pass" ;;
        e3:smoke_tcp_slo) [[ " ${DROPPED[*]-} " == *" tcp_slo "* ]] || smoke_tcp_slo ;;
        tune) [ "$(finished_runs "$IV_RESULTS/e1/qwen122_smoke")" -gt 0 ] 2> /dev/null || tune "$QWEN122" E=32,N=1024 ;;
        *)  campaign "$step" && return
            failed=$IV_RESULTS/${step/://}
            if [ "$(finished_runs "$failed")" -gt 0 ] 2> /dev/null && [ "${step%%:*}" = e3 ]; then
                DROPPED_ON[$model]=$(ask unfinished "$failed" | sed 's/\bnone\b//')
                note "    !! left out of E3 on $model, their smoke failed: ${DROPPED_ON[$model]:-none (the arm without a delayer failed)}"
            else
                BLOCKED[${step%%:*}:$model]=1
                note "    !! ${step%%:*} on $model is skipped: no finished smoke run"
            fi ;;
    esac
}

sequence() {
    local step gates=() steps=() list later=() section=gates
    note "SGLang $(installed_sglang_version), checkout $(git -C "$IV_REPO" rev-parse --short HEAD 2> /dev/null || echo unknown)," \
         "grid $GRID$([ -z "$DEADLINE" ] || echo ", until $(date -d "@$DEADLINE" '+%F %T')"), $(free_gb) GB free"
    list=$(ask steps --grid "$GRID" --results "$IV_RESULTS" ${STEPS[@]+"${STEPS[@]}"}) || { note "STOPPED: no steps"; return 1; }
    while read -r step; do
        if [ "$step" = -- ]; then section=steps; elif [ $section = gates ]; then gates+=("$step"); else steps+=("$step"); fi
    done <<< "$list"
    if [ -n "$DEADLINE" ]; then   # stops whatever runs after the deadline; the sequence then starts nothing
        # It ends with the sequence ($$), even a killed one: it would stop any later experiment. sleep does not hold the log.
        (while sleep "${WEEKEND_POLL_S:-60}" > /dev/null 2>&1 && kill -0 $$ 2> /dev/null; do ! expired || stop_step; done) &
        WATCHER=$!
        trap 'kill "$WATCHER" 2> /dev/null' EXIT
    fi
    for step in ${gates[@]+"${gates[@]}"}; do
        if expired; then break; fi
        if [ "$step" = tune ] || [ "$(model_of "$step")" = qwen122 ]; then
            if ! downloaded "$QWEN122"; then later+=("$step"); continue; fi
        fi
        gate "$step"
    done
    [ ${#later[@]} = 0 ] || note "$QWEN122 is not downloaded yet: its checks run before its first step"
    for step in ${steps[@]+"${steps[@]}"}; do
        if expired; then note "$step: not started, the budget is over"; continue; fi
        if [ "$(model_of "$step")" = qwen122 ] && [ ${#later[@]} -gt 0 ]; then
            if ! downloaded "$QWEN122"; then note "$step: skipped, $QWEN122 is not downloaded"; continue; fi
            for list in "${later[@]}"; do gate "$list"; done
            later=()
        fi
        if [ -n "${BLOCKED[${step%%:*}:$(model_of "$step")]:-}" ]; then note "$step: skipped, its smoke failed"; continue; fi
        if [ "$(ask hours "$step" --results "$IV_RESULTS")" = 0.0 ]; then note "$step: nothing left to run"; continue; fi
        if ! campaign "$step" && [[ $step == *pilot ]] && ! expired; then
            note "$step: again, from where it stopped"
            campaign "$step"
        fi
    done
    for step in ${steps[@]+"${steps[@]}"}; do   # the files small enough to leave the node
        list=$IV_RESULTS/${step%%:*}/${step#*:}
        list=${list%@cut}
        case $step in e3:*) list=$list/digest.csv ;; e4:repeat) list=$IV_RESULTS/e4/small/summary.txt ;; *) list=$list/summary.txt ;; esac
        [ ! -f "$list" ] || note "to send back: $list ($(wc -c < "$list") bytes)"
    done
    note "$(date '+%F %T')  the sequence ended"
    echo; echo "==== report: $REPORT"; cat "$REPORT"
}

preflight() {   # what would otherwise fail hours later; results that cannot be resumed are renamed here
    local list step reason directory model
    list=$(ask steps --grid "$GRID" --results "$IV_RESULTS" ${STEPS[@]+"${STEPS[@]}"}) || return 1
    if grep -q '^e4:' <<< "$list"; then require_mooncake || return 1; fi
    for model in $(grep -q ':qwen35_' <<< "$list" && echo Qwen/Qwen3.5-35B-A3B); do
        downloaded "$model" || { echo "$model is not downloaded: bash agentic_prefill/native/03_download_model.sh <hf endpoint> $model" >&2; return 1; }
    done
    if grep -q ':qwen122_' <<< "$list" && ! downloaded "$QWEN122"; then
        echo "!! $QWEN122 (250 GB) is not downloaded yet: the sequence starts, and skips its steps if they come before it is there." \
             "Download it beside: bash agentic_prefill/native/03_download_model.sh <hf endpoint> $QWEN122"
    fi
    if [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; then
        echo "$(free_gb) GB free on $IV_DATA, less than $MIN_FREE_GB (WEEKEND_MIN_FREE_GB=<GB> to run all the same)" >&2; return 1
    fi
    set_checks_aside p2_check tcpslo_check || return 1
    while read -r step; do
        case $step in *:*) ;; *) continue ;; esac
        reason=$(ask resume "$step" --results "$IV_RESULTS" --version "$(installed_sglang_version)")
        case $? in
            0) continue ;;
            3) ;;
            *) echo "cannot read the results of $step" >&2; return 1 ;;
        esac
        directory=$IV_RESULTS/${step/://}
        directory=${directory%@cut}
        if [ "$step" = e3:load_sweep ]; then
            echo "load_sweep's finished runs cannot be resumed: $reason. Rename $directory to measure them all again" >&2; return 1
        fi
        [ ! -d "$directory" ] || set_aside "$directory" "$reason" || return 1
    done <<< "$list"
}

ACTION=${1:-}
[ $# -gt 0 ] && shift
GRID=full
HOURS=
FOREGROUND=
RUN=
DEADLINE=
WATCHER=   # the deadline's, global for the EXIT trap
STEPS=()
while [ $# -gt 0 ]; do
    case $1 in
        --grid) GRID=${2:?--grid full, cut or cut-first}; shift ;;
        --hours) HOURS=${2:?--hours <hours>}; shift ;;
        --foreground) FOREGROUND=1 ;;
        --run-dir=*) RUN=${1#*=} ;;          # _run's
        --deadline=*) DEADLINE=${1#*=} ;;    # _run's
        *:*) STEPS+=("$1") ;;
        *) echo "unknown option '$1'" >&2; exit 2 ;;
    esac
    shift
done
case $ACTION in
    plan) ask plan --grid "$GRID" --results "$IV_RESULTS" ${STEPS[@]+"${STEPS[@]}"} ;;
    run)
        if running "$SEQUENCE|$CHECK_DRIVER|$EXPERIMENTS|$SERVERS"; then
            echo "a sequence, a check, an experiment or an SGLang server of yours is already running: stop it first" >&2
            exit 1
        fi
        if ! require_pinned_sglang; then bash "$NATIVE/01_install_sglang.sh" && require_pinned_sglang || exit 1; fi
        preflight || { echo "nothing started" >&2; exit 1; }
        ask plan --grid "$GRID" --results "$IV_RESULTS" ${STEPS[@]+"${STEPS[@]}"} || exit 1
        RUN=$IV_RESULTS/weekend/$(date +%Y%m%d_%H%M%S)
        mkdir -p "$RUN"
        ARGUMENTS=("--run-dir=$RUN" --grid "$GRID" ${STEPS[@]+"${STEPS[@]}"})
        [ -z "$HOURS" ] || ARGUMENTS+=("--deadline=$(python3 -c 'import sys, time; print(int(time.time() + float(sys.argv[1]) * 3600))' "$HOURS")")
        if [ -n "$FOREGROUND" ]; then
            bash "$SCRIPT" _run "${ARGUMENTS[@]}" 2>&1 | tee -a "$RUN/log.txt"
            exit "${PIPESTATUS[0]}"
        fi
        setsid nohup bash "$SCRIPT" _run "${ARGUMENTS[@]}" >> "$RUN/log.txt" 2>&1 < /dev/null &
        echo "started (pid $!); you can log out. Follow it (Ctrl-C leaves it running):"
        echo "    tail -f $RUN/log.txt"
        echo "What is done so far: cat $RUN/report.txt"
        echo "Stop it: bash agentic_prefill/native/weekend.sh stop"
        ;;
    _run)
        REPORT=$RUN/report.txt
        sequence
        ;;
    stop)
        # The sequence first, so that it does not start the next step.
        pkill -TERM -u "$USER" -f "$SEQUENCE" && echo "the sequence is stopped" || echo "no sequence running"
        stop_step
        exit 0
        ;;
    *)
        sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
        exit 2
        ;;
esac
