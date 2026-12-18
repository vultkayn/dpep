# What overnight.sh and weekend.sh share: their steps, one after the other, and the processes they look for. Sourced after
# env.sh, with NATIVE set; step and note write into RUN, the sequence's directory, and REPORT, its report.txt.
# This user's processes, anchored on the command line's start, as p1_check.sh's.
SEQUENCE='^bash .*(overnight|weekend)[.]sh _run( |$)'
CHECK_DRIVER='^bash .*p1_check[.]sh _run( |$)'
EXPERIMENTS='^[^ ]*python[0-9.]* -m agentic_prefill[.](e1|e1b|e2|e3|e4|zgrid)[.]run( |$)'
SERVERS='^[^ ]*python[0-9.]* -m sglang[.]launch_server( |$)|^sglang::'

running() { pgrep -u "$USER" -f "$1" > /dev/null; }

driver_running() { running "^[^ ]*python[0-9.]* -m agentic_prefill[.]$1[.]run( |\$)"; }   # driver_running <e1|...|e4>

set_aside() {   # set_aside <results directory> <why>
    local target
    target=$1-set-aside-$(date +%Y%m%d_%H%M%S)
    mv -- "$1" "$target" && echo "== $1: $2; now $target"
}

set_checks_aside() {   # set_checks_aside <p2_check|tcpslo_check>...: those of another SGLang build, which a check refuses
    local check
    for check in "$@"; do
        if [ -f "$IV_RESULTS/$check/meta.env" ] && compgen -G "$IV_RESULTS/$check/*/DONE" > /dev/null \
                && ! grep -qx "SGLANG_COMMIT=$IV_SGLANG_COMMIT" "$IV_RESULTS/$check/meta.env"; then
            set_aside "$IV_RESULTS/$check" "another SGLang build's" || return 1
        fi
    done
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

note_counts() {   # note_counts <campaign> [<step>]: its driver's count of finished runs
    local counts
    counts=$(grep -o "campaign $1: .*" "$RUN/${2:-$1}.txt" | tail -n 1 | cut -c1-600)
    [ -z "$counts" ] || note "    $counts"
}

stop_step() {   # the check or the campaign that runs, with its server, each driver by its own script: another's would
    local experiment    # kill the server under it, and it would start a new one
    if running "$CHECK_DRIVER"; then bash "$NATIVE/p2_check.sh" stop; fi
    for experiment in e1 e1b e2 e4; do
        if driver_running "$experiment"; then bash "$NATIVE/${experiment}_stop.sh"; fi
    done
    if running "$EXPERIMENTS|$SERVERS"; then bash "$NATIVE/e3_stop.sh"; fi
}
