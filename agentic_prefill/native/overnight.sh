#!/usr/bin/env bash
# E3's sweep and everything before it, then E2 on Qwen3.5, in one detached sequence on the node
# (agentic_prefill/README.md, "E3"):
#   in this shell, so that a failure shows before you leave:
#     install      01_install_sglang.sh, unless the venv holds native.yaml's SGLang already (~10-20 min)
#     qwen35 code  branch hybrid-qwen35, which alone can run the last step, fetched into a worktree of its own,
#                  $IV_DATA/native/checkouts/hybrid-qwen35: E3 runs this checkout's code, unchanged. Without a fetch,
#                  the branch as this clone has it. Its SGLang pin and the campaign's plan are checked here
#     set aside    results of another SGLang build, which p2_check.sh and E3 refuse to resume, renamed
#                  <dir>-set-aside-<time>, none deleted. The pilot is kept, whatever its build (its engines have no
#                  delayer), if it found a knee on the workload and settings e3.yaml has now; else it runs again, and
#                  the campaigns whose loads came from the old one are set aside too
#   then detached, one after the other (estimates):
#     smoke, smoke_work_aware   E3's two short campaigns (~30 min)
#     p2_check                  the delayer's GPU check on E3's own arms, atom and work_aware, under separate batching,
#                               the sweep's (~35 min); under mixed batching too with --small (~70 min); none with
#                               --skip-check. The check's other arms run the delayer without its cost gate, as the build
#                               before did (3153ef0dfb): its p2_check holds for them
#     pilot                     the two knees (~3 h), unless kept
#     small                     with --small only (~12 h)
#     load_sweep                10 engines at 3 loads (~11.5 h)
#     qwen35_full_eager         E2 on Qwen3.5-35B-A3B, from hybrid-qwen35's worktree (~3.5 h); not with --skip-qwen35
# ~19 h in all, ~31 h with --small. Each campaign's summary follows it, E3's figures too. Only two failures end E3:
# no run of smoke finished (nothing would run), no knee after two tries of the pilot (the sweep has no load); E2 on
# Qwen3.5 needs neither and runs all the same. After any other the next step runs, and the report says
# it: the GPUs would be idle, and every step resumes. If p2_check does not pass, load_sweep_plain runs in place of
# load_sweep (small_plain of small), its results apart: the same engines, but ATOM's delayer without its cost gate, decode interval
# and queue limit, in atom and workaware. These are the settings of p2_check's other four arms, which passed on the
# build before (user, 2026-12-16), and the pinned build decides as that one did without the gate.
#     bash agentic_prefill/native/overnight.sh run [--small] [--skip-check] [--skip-qwen35] [--foreground]
#     bash agentic_prefill/native/overnight.sh stop      the sequence, then the step it is in and its server
# The same `run` resumes: finished runs, arms and pilot steps are skipped.
# Results where each step puts them, and in $IV_DATA/native/results/overnight/<time>/: report.txt (what each step did,
# the check's verdict, where everything is; written as the steps end), log.txt (all the output) and <step>.txt (one's).
set -uo pipefail
NATIVE=$(cd "$(dirname "$0")" && pwd)
SCRIPT=$NATIVE/$(basename "$0")
source "$NATIVE/env.sh"
# p2_check.sh's names of E3's atom and work_aware arms (e3.yaml's flags), per batching.
SEPARATE_ARMS=(d4-sep-atom-i4-q5000-g5235 d4-sep-atom-i4-q5000-w5235)
MIXED_ARMS=(d4-mixed-atom-i4-q5000-g5235 d4-mixed-atom-i4-q5000-w5235)
# E2 on Qwen3.5: e2_run.sh's arguments, the branch that has its config and code, and that branch's worktree.
QWEN35_E2=(qwen35_full_eager --config agentic_prefill/e2/e2_qwen35.yaml)
QWEN35_BRANCH=hybrid-qwen35
QWEN35_REPO=$IV_NATIVE/checkouts/$QWEN35_BRANCH
# This user's processes, anchored on the command line's start, as p1_check.sh's.
SEQUENCE='^bash .*overnight[.]sh _run( |$)'
CHECK_DRIVER='^bash .*p1_check[.]sh _run( |$)'
EXPERIMENTS='^[^ ]*python[0-9.]* -m agentic_prefill[.](e1|e1b|e2|e3|e4|zgrid)[.]run( |$)'
E2_DRIVER='^[^ ]*python[0-9.]* -m agentic_prefill[.]e2[.]run( |$)'
SERVERS='^[^ ]*python[0-9.]* -m sglang[.]launch_server( |$)|^sglang::'

running() { pgrep -u "$USER" -f "$1" > /dev/null; }

set_aside() {   # set_aside <results directory> <why>
    local target
    target=$1-set-aside-$(date +%Y%m%d_%H%M%S)
    mv -- "$1" "$target" && echo "== $1: $2; now $target"
}

campaign_state() {   # campaign_state <campaign>: run, aside (its finished runs are another build's) or keep (the pilot)
    (activate_runtime; cd "$IV_REPO" && python - "$IV_RESULTS/e3/$1" "$(installed_sglang_version)" <<'PYTHON'
import sys
from pathlib import Path

from agentic_prefill.e3 import plan, run

campaign_dir, version = Path(sys.argv[1]), sys.argv[2]


def settings(config: dict) -> list:
    """What the pilot's knee depends on."""
    return [config.get("model_path"), config["workload"], config["pacing"], config["engine"],
            config["campaigns"]["pilot"], config["alignments"]["none"],
            config["analysis"].get("overload")]


try:
    run.check_build(campaign_dir, version)
    other_build = False
except AssertionError:
    other_build = True
state = "aside" if other_build else "run"
if campaign_dir.name == "pilot" and (campaign_dir / "e3.yaml").exists():
    if settings(plan.read_config(campaign_dir / "e3.yaml")) != settings(plan.read_config()):
        state = "aside"
    else:
        pilot = plan.read_pilot(campaign_dir / plan.PILOT_FILE)
        if pilot and pilot["knee_rate"] is not None and "running" not in pilot["search_outcome"].values():
            state = "keep"
print(state)
PYTHON
    )
}

# $QWEN35_REPO at the tip of origin's $QWEN35_BRANCH (detached: the branch may be checked out elsewhere), then what would
# otherwise fail hours later: the installed SGLang is its pin, its config has the campaign.
qwen35_checkout() {
    local commit plan
    if git -C "$IV_REPO" fetch --quiet origin "$QWEN35_BRANCH"; then commit=$(git -C "$IV_REPO" rev-parse FETCH_HEAD)
    else
        commit=$(git -C "$IV_REPO" rev-parse --verify --quiet "refs/remotes/origin/$QWEN35_BRANCH^{commit}" \
                 || git -C "$IV_REPO" rev-parse --verify --quiet "refs/heads/$QWEN35_BRANCH^{commit}") \
            || { echo "no branch $QWEN35_BRANCH in $IV_REPO, and no fetch of it" >&2; return 1; }
        echo "== $QWEN35_BRANCH: not fetched, as this clone has it"
    fi
    if [ -e "$QWEN35_REPO/.git" ]; then git -C "$QWEN35_REPO" checkout --quiet --detach "$commit"
    else git -C "$IV_REPO" worktree add --quiet --force --detach "$QWEN35_REPO" "$commit"; fi || return 1
    plan=$(IV_REPO=$QWEN35_REPO; source "$IV_REPO/agentic_prefill/native/env.sh"
           require_pinned_sglang 2>&1 || exit 1
           activate_runtime; cd "$IV_REPO" && python -m agentic_prefill.e2.plan "${QWEN35_E2[@]}" 2>&1) \
        || { echo "$plan" >&2; return 1; }
    echo "== ${QWEN35_E2[0]}: $QWEN35_BRANCH $(git -C "$QWEN35_REPO" log -1 --format='%h %s') in $QWEN35_REPO;" \
         "$(tail -n 1 <<< "$plan")"
}

note() { echo "$*" | tee -a "$REPORT"; }

# step <name> <command...>: runs it, its output also in <name>.txt, notes its outcome and time; returns its status.
# Leaves no SGLang server behind.
step() {
    local name=$1 start=$SECONDS status=0
    shift
    echo; echo "==== $name: $(date '+%F %T')"
    "$@" 2>&1 | tee "$RUN/$name.txt"
    status=${PIPESTATUS[0]}
    note "$(date '+%F %T')  $name: $([ $status = 0 ] && echo finished || echo "FAILED (exit $status)"), $(((SECONDS - start + 59) / 60)) min"
    for _ in $(seq 24); do running "$SERVERS" || return $status; sleep 5; done
    note "    an SGLang server outlived $name by 2 min: stopped"
    bash "$NATIVE/e3_stop.sh"
    return $status
}

# plain_config <file>: e3.yaml with ATOM's delayer as p2_check's arms without the cost gate have it, and the campaigns
# load_sweep_plain and small_plain, load_sweep's and small's engines with it.
plain_config() {
    (activate_runtime; cd "$IV_REPO" && python - "$1" <<'PYTHON'
import sys
from pathlib import Path

import yaml

from agentic_prefill.e3 import plan

config = plan.read_config()
for alignment in ("atom", "work_aware"):
    flags = config["alignments"][alignment]["flags"]
    del flags["atom_prefill_delayer_decode_interval"], flags["atom_prefill_delayer_max_queue_ms"]
    flags["atom_prefill_delayer_cost_gate"] = "off"
for campaign in ("small", "load_sweep"):
    config["campaigns"][f"{campaign}_plain"] = config["campaigns"][campaign]
Path(sys.argv[1]).write_text(yaml.safe_dump(config, sort_keys=False))
PYTHON
    )
}

note_counts() {   # note_counts <campaign>: its driver's count of finished runs
    local counts
    counts=$(grep -o "campaign $1: .*" "$RUN/$1.txt" | tail -n 1 | cut -c1-600)
    [ -z "$counts" ] || note "    $counts"
}

campaign() {   # campaign <name> [<e3_run.sh option>...]: an E3 campaign, its count of finished runs and its summary
    local status=0
    step "$1" bash "$NATIVE/e3_run.sh" "$@" --foreground || status=$?
    note_counts "$1"
    if [ -d "$IV_RESULTS/e3/$1" ]; then
        bash "$NATIVE/e3_summarize.sh" "$1" > "$RUN/summarize_$1.txt" 2>&1 \
            && note "    summary: $IV_RESULTS/e3/$1/summary.txt" \
            || note "    its summary FAILED: $RUN/summarize_$1.txt"
        bash "$NATIVE/e3_figures.sh" "$1" > "$RUN/figures_$1.txt" 2>&1 \
            && note "    figures: $IV_RESULTS/e3/$1/figures" \
            || note "    no figures: $(grep . "$RUN/figures_$1.txt" | tail -n 1)"
    fi
    return $status
}

# E2 on Qwen3.5 by its branch's scripts, each given its worktree as IV_REPO (one exported here would be this checkout).
e2_qwen35() {
    local name=${QWEN35_E2[0]} scripts=$QWEN35_REPO/agentic_prefill/native status=0
    step "$name" env IV_REPO="$QWEN35_REPO" bash "$scripts/e2_run.sh" "${QWEN35_E2[@]}" --foreground || status=$?
    note "    $QWEN35_BRANCH $(git -C "$QWEN35_REPO" rev-parse --short HEAD)"
    note_counts "$name"
    env IV_REPO="$QWEN35_REPO" bash "$scripts/e2_summarize.sh" "$name" > "$RUN/summarize_$name.txt" 2>&1 \
        && note "    summary, without I(t), which its traces give: bash $scripts/e2_summarize.sh $name --traces" \
        || note "    its summary FAILED: $RUN/summarize_$name.txt"
    return $status
}

end() {   # end <what>: the files small enough to leave the node, then the report
    local digest
    for digest in "$IV_RESULTS"/e3/{pilot,small,small_plain,load_sweep,load_sweep_plain}/digest.csv \
                  "$IV_RESULTS/e2/${QWEN35_E2[0]}/summary.txt"; do
        [ ! -f "$digest" ] || note "to send back: $digest ($(wc -c < "$digest") bytes)"
    done
    note "$(date '+%F %T')  $1"
    echo; echo "==== report: $REPORT"; cat "$REPORT"
}

e3_steps() {
    local finished verdict plain= options=() arms=("${SEPARATE_ARMS[@]}")
    if ! campaign smoke; then
        finished=$(grep -c '"status": "finished"' "$IV_RESULTS/e3/smoke/steps.jsonl" 2> /dev/null)
        if [ "${finished:-0}" = 0 ]; then note "E3 STOPPED: no run of smoke finished"; return 1; fi
    fi
    campaign smoke_work_aware
    if [ -n "$SKIP_CHECK" ]; then note "p2_check: skipped (--skip-check): the delayer is not checked on this build"
    else
        [ -z "$SMALL" ] || arms+=("${MIXED_ARMS[@]}")
        step p2_check bash "$NATIVE/p2_check.sh" run --foreground "${arms[@]}"
        # Its exit status does not tell the verdict.
        verdict=$(grep '^VERDICT' "$IV_RESULTS/p2_check/summary.txt" 2> /dev/null)
        grep -E '^(FAIL|WARN) ' "$IV_RESULTS/p2_check/summary.txt" 2> /dev/null | sed 's/^/    /' | tee -a "$REPORT"
        note "    p2_check ${verdict:-VERDICT: none}"
        if [[ $verdict != "VERDICT: PASSED"* ]]; then
            if plain_config "$RUN/e3_plain.yaml"; then
                plain=_plain
                options=(--config "$RUN/e3_plain.yaml")
                note "    !! not passed: load_sweep_plain in place of load_sweep, ATOM's delayer without cost gate, interval, queue limit"
            else note "    !! not passed, and no plain config: the sweep's atom and workaware arms are suspect"; fi
        fi
    fi
    if [ "$(campaign_state pilot)" = keep ]; then note "pilot: kept ($IV_RESULTS/e3/pilot/pilot.json)"
    elif ! campaign pilot && ! { note "pilot: again, from where it stopped"; campaign pilot; }; then
        note "E3 STOPPED: the pilot did not finish, so the sweep has no load"; return 1
    fi
    if [ "$(campaign_state pilot)" != keep ]; then note "E3 STOPPED: the pilot found no knee"; return 1; fi
    [ -z "$SMALL" ] || campaign "small$plain" ${options[@]+"${options[@]}"}
    campaign "load_sweep$plain" ${options[@]+"${options[@]}"}
}

sequence() {
    note "SGLang $(installed_sglang_version), checkout $(git -C "$IV_REPO" rev-parse --short HEAD 2> /dev/null || echo unknown)"
    e3_steps
    if [ -n "$SKIP_QWEN35" ]; then note "${QWEN35_E2[0]}: skipped (--skip-qwen35)"; else e2_qwen35; fi
    end "the sequence ended"
}

ACTION=${1:-}
[ $# -gt 0 ] && shift
SMALL=
SKIP_CHECK=
SKIP_QWEN35=
FOREGROUND=
RUN=
OPTIONS=()
for argument in "$@"; do
    case $argument in
        --small) SMALL=1; OPTIONS+=("$argument") ;;
        --skip-check) SKIP_CHECK=1; OPTIONS+=("$argument") ;;
        --skip-qwen35) SKIP_QWEN35=1; OPTIONS+=("$argument") ;;
        --foreground) FOREGROUND=1 ;;
        --run-dir=*) RUN=${argument#*=} ;;   # _run's
        *) echo "unknown option '$argument'" >&2; exit 2 ;;
    esac
done
case $ACTION in
    run)
        if running "$SEQUENCE|$CHECK_DRIVER|$EXPERIMENTS|$SERVERS"; then
            echo "a sequence, a check, an experiment or an SGLang server of yours is already running: stop it first" >&2
            exit 1
        fi
        if ! require_pinned_sglang; then bash "$NATIVE/01_install_sglang.sh" && require_pinned_sglang || exit 1; fi
        if [ -z "$SKIP_QWEN35" ] && ! qwen35_checkout; then
            echo "E2 on Qwen3.5 cannot run (above): nothing started. The night without it: --skip-qwen35" >&2
            exit 1
        fi
        if [ -f "$IV_RESULTS/p2_check/meta.env" ] && compgen -G "$IV_RESULTS/p2_check/*/DONE" > /dev/null \
                && ! grep -qx "SGLANG_COMMIT=$IV_SGLANG_COMMIT" "$IV_RESULTS/p2_check/meta.env"; then
            set_aside "$IV_RESULTS/p2_check" "another SGLang build's" || exit 1
        fi
        PILOT_ASIDE=
        for name in smoke smoke_work_aware pilot small small_plain load_sweep load_sweep_plain; do
            [ -d "$IV_RESULTS/e3/$name" ] || continue
            state=$(campaign_state "$name") || { echo "cannot read $IV_RESULTS/e3/$name" >&2; exit 1; }
            case $name in pilot) [ "$state" != aside ] || PILOT_ASIDE=1 ;; smoke*) ;; *) [ -z "$PILOT_ASIDE" ] || state=aside ;; esac
            [ "$state" != aside ] || set_aside "$IV_RESULTS/e3/$name" "another SGLang build's, or other settings'" || exit 1
        done
        RUN=$IV_RESULTS/overnight/$(date +%Y%m%d_%H%M%S)
        mkdir -p "$RUN"
        if [ -n "$FOREGROUND" ]; then
            bash "$SCRIPT" _run "--run-dir=$RUN" ${OPTIONS[@]+"${OPTIONS[@]}"} 2>&1 | tee -a "$RUN/log.txt"
            exit "${PIPESTATUS[0]}"
        fi
        setsid nohup bash "$SCRIPT" _run "--run-dir=$RUN" ${OPTIONS[@]+"${OPTIONS[@]}"} >> "$RUN/log.txt" 2>&1 < /dev/null &
        echo "started (pid $!); you can log out. Follow it (Ctrl-C leaves it running):"
        echo "    tail -f $RUN/log.txt"
        echo "Stop it: bash agentic_prefill/native/overnight.sh stop"
        echo "In the morning: cat $RUN/report.txt"
        ;;
    _run)
        REPORT=$RUN/report.txt
        sequence
        ;;
    stop)
        # The sequence first, so that it does not start the next step.
        pkill -TERM -u "$USER" -f "$SEQUENCE" && echo "the sequence is stopped" || echo "no sequence running"
        if running "$CHECK_DRIVER"; then bash "$NATIVE/p2_check.sh" stop; fi
        # Each driver by its own script: e3_stop.sh would kill the server under E2's, which would start another.
        if running "$E2_DRIVER"; then bash "$NATIVE/e2_stop.sh"; fi
        if running "$EXPERIMENTS|$SERVERS"; then bash "$NATIVE/e3_stop.sh"; fi
        exit 0
        ;;
    *)
        sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
        exit 2
        ;;
esac
