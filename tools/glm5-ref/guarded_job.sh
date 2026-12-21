#!/usr/bin/env bash
# Runs one command beside work that must not be slowed down, and stops it when it gets in the way.
#
# usage: tools/glm5-ref/guarded_job.sh [options] NAME -- COMMAND...
#   --dir DIR             NAME.log and decode-NAME.log go there (default: the working directory)
#   --lock FILE           held while COMMAND runs; taken already: the job is not started
#   --quiet-minutes N     the job starts only once no job logged in --dir started, ended or was
#                         stopped less than N minutes before (default 0)
#   --memory-high SIZE    the job runs in a transient scope with this memory high limit (for
#                         example 50G): above it the kernel reclaims this job's own cold file
#                         pages, so a run that maps a big model fills no one's node. The scope
#                         is made with sudo -n systemd-run --scope and the job runs in it as the
#                         user who asked; when the scope cannot be made the job is not started,
#                         never run without the cap. The scope's own accounting (memory.stat's
#                         file pages, memory.current, memory.events' high) is logged with the
#                         memory lines.
#   --under COMMAND       COMMAND runs under this prefix, for example "nice -n 10 ionice -c3"
#   --after COMMAND       a shell command that runs once COMMAND and every process it started
#                         are gone, however it ended. A page drop belongs here: it cannot reach
#                         the pages of a file while a process still maps it
#   --relief COMMAND      a shell command that frees memory; it runs whenever MemAvailable is
#                         under --relief-gib
#   --start-gib N         not started under N GiB of MemAvailable (default 60)
#   --relief-gib N        (default 60)
#   --stop-gib N          stopped under N GiB of MemAvailable (default 20)
#   --start-psi N         not started with memory pressure some avg10 over N (default 5)
#   --stop-psi N          stopped with it over N on two samples in a row (default 5)
#   --node N[:GIB]        a NUMA node whose MemFree and FilePages are logged every ten seconds;
#                         with GIB, stopped when its MemFree has fallen by more than GIB GiB
#                         since the start
#   --free NODE A B       node NODE (watched from here on): not started under A GiB of MemFree,
#                         stopped under B
#   --file-pages NODE A B node NODE (watched from here on): not started with A GiB of file pages
#                         or more, stopped over B
#   --decode-log CMD      a shell command that prints the log of the work that must not be slowed,
#                         for example "sudo -n tail -c 8000000 /var/log/<file>". Read every minute:
#                         the median of its lines' "tokens per second" (those of "eval time ="
#                         lines, not "prompt eval time" ones) stamped in the ten minutes before
#                         goes to decode-NAME.log, and the one before the job goes to NAME.log
#                         before the job starts. A line is stamped with a leading UTC timestamp,
#                         YYYY-MM-DDTHH:MM:SS, as container logs are.
#   --decode-drop PCT     stopped when that median stays under 100 - PCT percent of the one before
#                         the job for --decode-minutes minutes (default 20)
#   --decode-minutes N    (default 5)
#   --detach              NAME is a new tmux session that runs the job, not this shell
# NAME.log gets the state before and after, COMMAND's output and, every ten seconds, MemAvailable,
# the memory pressure, each watched node's MemFree and FilePages and the scope's own accounting.
# When COMMAND has ended, whatever it started and is still running is ended and counted in the
# log, --after runs, and the state is written again. A NAME that has a log already is refused:
# every job keeps its own. COMMAND runs in a session of its own where setsid(1) exists.
# Exit status: COMMAND's own, or 2 for a usage error, 3 for not started (a limit reached
# already), 4 for a lock taken, 5 for a scope that could not be made, 149 for a COMMAND stopped
# by a limit.
set -uo pipefail

usage() { sed -n '/^# usage:/,/^# Exit status/p' "$0" | sed 's/^# \{0,1\}//'; }
whole() { [[ $2 =~ ^[0-9]+$ ]] || { echo "$1 must be a whole number, not $2" >&2; exit 2; }; }
amount() { [[ $2 =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "$1 must be a number of GiB, not $2" >&2; exit 2; }; }

self=$0
[[ $self == */* ]] && self=$(cd "$(dirname "$self")" && pwd -P)/$(basename "$self")
pass=("$self")
dir=. lock= under= after= relief= decode_log= detach=
quiet_minutes=0 start_gib=60 relief_gib=60 stop_gib=20 start_psi=5 stop_psi=5
decode_drop=20 decode_minutes=5 memory_high=
declare -A watched node_drop free_start free_run pages_start pages_run
nodes=()
# take VAR VALUE OPTION: set VAR and carry the option on to the session or the prefix
take() {
    [[ -n $2 ]] || { echo "$3 needs a value" >&2; exit 2; }
    printf -v "$1" '%s' "$2"
    pass+=("$3" "$2")
}
# node VALUE OPTION: N or N:GIB; every node named anywhere is watched
node() {
    [[ -n ${1:-} && ${1%%:*} =~ ^[0-9]+$ ]] || { echo "$2 needs a node number, N or N:GIB" >&2; exit 2; }
    watch "${1%%:*}"
    if [[ ${1#*:} != "$1" ]]; then
        amount "$2" "${1#*:}"
        node_drop[${1%%:*}]=${1#*:}
    fi
    pass+=("$2" "$1")
}
# limit VAR_PREFIX NODE A B OPTION: A at the start, B while the job runs
limit() {
    [[ -n ${4:-} && $2 =~ ^[0-9]+$ ]] || { echo "$5 needs a node and two numbers of GiB" >&2; exit 2; }
    amount "$5" "$3"
    amount "$5" "$4"
    watch "$2"
    printf -v "${1}_start[$2]" '%s' "$3"
    printf -v "${1}_run[$2]" '%s' "$4"
    pass+=("$5" "$2" "$3" "$4")
}
watch() {
    if [[ -z ${watched[$1]:-} ]]; then
        watched[$1]=1
        nodes+=("$1")
    fi
}
while (($#)); do
    case $1 in
        --dir) take dir "${2-}" "$1"; shift 2 ;;
        --lock) take lock "${2-}" "$1"; shift 2 ;;
        --quiet-minutes) take quiet_minutes "${2-}" "$1"; whole "$1" "$quiet_minutes"; shift 2 ;;
        --under) take under "${2-}" "$1"; shift 2 ;;
        --after) take after "${2-}" "$1"; shift 2 ;;
        --relief) take relief "${2-}" "$1"; shift 2 ;;
        --decode-log) take decode_log "${2-}" "$1"; shift 2 ;;
        --start-gib) take start_gib "${2-}" "$1"; whole "$1" "$start_gib"; shift 2 ;;
        --relief-gib) take relief_gib "${2-}" "$1"; whole "$1" "$relief_gib"; shift 2 ;;
        --stop-gib) take stop_gib "${2-}" "$1"; whole "$1" "$stop_gib"; shift 2 ;;
        --start-psi) take start_psi "${2-}" "$1"; amount "$1" "$start_psi"; shift 2 ;;
        --stop-psi) take stop_psi "${2-}" "$1"; amount "$1" "$stop_psi"; shift 2 ;;
        --node) node "${2-}" "$1"; shift 2 ;;
        --free) limit free "${2-}" "${3-}" "${4-}" "$1"; shift 4 ;;
        --file-pages) limit pages "${2-}" "${3-}" "${4-}" "$1"; shift 4 ;;
        --decode-drop) take decode_drop "${2-}" "$1"; whole "$1" "$decode_drop"; shift 2 ;;
        --decode-minutes) take decode_minutes "${2-}" "$1"; whole "$1" "$decode_minutes"; shift 2 ;;
        --detach) detach=1; shift ;;
        --memory-high) take memory_high "${2-}" "$1"; shift 2 ;;
        --help) usage; exit 0 ;;
        -*) echo "unknown option $1" >&2; usage >&2; exit 2 ;;
        *) break ;;
    esac
done
if [[ ! ${1:-} || ${2:-} != -- || $# -lt 3 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    usage >&2
    exit 2
fi
name=$1
shift 2
pass+=("$name" -- "$@")
# refuse_taken: before anything starts a session or changes the shell this one has to answer for
refuse_taken() {
    if [[ -e $dir/$name.log || -e $dir/$name.stopped ]]; then
        echo "$name has a log in $dir already: every job keeps its own, choose another name" >&2
        exit 2
    fi
    if [[ $detach ]] && tmux has-session -t "=$name" 2>/dev/null; then
        echo "a tmux session named $name exists" >&2
        exit 2
    fi
}

mkdir -p -- "$dir"
dir=$(cd -- "$dir" && pwd -P)
log=$dir/$name.log
dec=$dir/decode-$name.log
stopped=$dir/$name.stopped

# The job runs where it was asked to, each step a re-execution that carries the options on:
# in a tmux session of its own, then in a transient scope with a memory high limit, then under
# the prefix (so the guards run there too).
if [[ $detach && -z ${TMUX:-} ]]; then
    refuse_taken
    exec tmux new-session -d -s "$name" "$(printf '%q ' "${pass[@]}")"
fi
# scope_stat: the job's own scope's memory.stat, when it has a scope
scope_stat=
if [[ $memory_high ]]; then
    own_cgroup=$(awk -F: '$1 == "0" { print $3 }' /proc/self/cgroup)
    if [[ $own_cgroup != */"fwe-$name.scope" ]]; then
        refuse_taken
        user=$(id -un)
        if ! sudo -n systemd-run --scope --quiet --unit="fwe-$name-probe" \
                -p "MemoryHigh=$memory_high" -p MemorySwapMax=0 -- true; then
            echo "NOT STARTED: no scope could be made with MemoryHigh=$memory_high (sudo -n systemd-run); a job that asked for a cap is never run without it" \
                >> "$log"
            exit 5
        fi
        # systemd-run --scope keeps the user it was started as: the job goes back to who asked
        exec sudo -n systemd-run --scope --quiet --unit="fwe-$name" \
            -p "MemoryHigh=$memory_high" -p MemorySwapMax=0 -- sudo -n -u "$user" -- "${pass[@]}"
    fi
    scope_stat=/sys/fs/cgroup$own_cgroup/memory.stat
fi
# The prefix is applied once, by a re-execution; the session and the scope get the options as
# they came.
if [[ $under && -z ${GUARDED_JOB_INNER:-} ]]; then
    refuse_taken
    export GUARDED_JOB_INNER=1
    # shellcheck disable=SC2086
    exec $under "${pass[@]}"
fi

if [[ -e $log || -e $stopped ]]; then
    echo "$name has a log in $dir already: every job keeps its own, choose another name" >&2
    exit 2
fi
if [[ $lock ]]; then
    exec 9>"$lock"
    flock -n 9 || { echo "$lock is taken: $name not started" >> "$log"; exit 4; }
fi

mem() { awk '/MemAvailable/ {print $2}' /proc/meminfo; }
psi() { awk '/^some/ { sub("avg10=", "", $2); print $2 }' /proc/pressure/memory; }
# node_kb N COUNTER: a counter of a NUMA node's meminfo, in kB; gib KIB: the same in GiB
node_kb() { awk -v n="$1" -v c="$2" '$1 == "Node" && $2 == n && $3 == c ":" { print $4 }' "/sys/devices/system/node/node$1/meminfo"; }
gib() { awk -v kb="$1" 'BEGIN { printf "%.2f", kb / 1048576 }'; }
# over A B: is A over B, as decimal numbers
over() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a > b) }'; }
# decode_median SINCE UNTIL: the median speed of the lines stamped in [SINCE, UNTIL), and how many
decode_median() {
    bash -c "$decode_log" 2>/dev/null |
        awk -v a="$1" -v b="$2" \
            '/ eval time = / && !/prompt eval time/ && substr($1, 1, 19) >= a && substr($1, 1, 19) < b { print $(NF - 3) }' |
        sort -g |
        awk '{ v[NR] = $1 } END { if (NR) printf "%.2f %d\n", v[int((NR + 1) / 2)], NR; else print "none 0\n" }'
}
# scope_line: the job's own scope as its cgroup tells it (file pages and memory in use from
# memory.stat, the times over the high limit from memory.events), when it has a scope and the
# files can be read
scope_line() {
    [[ -n $scope_stat && -r $scope_stat ]] || return 0
    awk -v cur="$(cat "${scope_stat%/*}/memory.current" 2>/dev/null)" \
        -v over="$(awk '$1 == "high" { print $2 }' "${scope_stat%/*}/memory.events" 2>/dev/null)" '
        $1 == "file" { file = $2 }
        END { printf " scope_file_GiB=%.2f scope_mem_GiB=%.2f scope_high=%s", file / 1073741824, cur / 1073741824, over }' \
        "$scope_stat"
}
state() {
    local n
    echo "--- $1 $(date -u +%FT%TZ)"
    free -g | sed -n 1,2p
    echo "memory pressure some: $(grep '^some' /proc/pressure/memory)"
    [[ $scope_stat ]] && echo "scope$(scope_line)"
    for n in "${nodes[@]}"; do
        echo "NUMA node $n: $(grep -E 'MemFree|FilePages' "/sys/devices/system/node/node$n/meminfo" | awk '{ print $3, $4, $5 }' | tr '\n' ' ')"
    done
}

# A decode baseline is only worth something when nothing of ours ran before it.
if (( quiet_minutes )); then
    last=$(grep -ho '20[0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9:]\{8\}Z' -- "$dir"/*.log 2>/dev/null | sort | tail -n 1)
    if [[ $last ]]; then
        ready=$(( $(date -u -d "$last" +%s) + quiet_minutes * 60 ))
        if (($(date +%s) < ready)); then
            echo "$(date -u +%FT%TZ) waiting: the last job here ended or was stopped at $last, $quiet_minutes quiet minutes asked" \
                >> "$log"
            sleep $(( ready - $(date +%s) ))
        fi
    fi
fi
{
    state "start $name"
    [[ $under ]] && echo "under: $under"
    [[ $decode_log ]] && echo "decode log: $decode_log"
    echo "command: $*"
} >> "$log" 2>&1
refused=
(( $(mem) >= start_gib * 1048576 )) || refused+=" MemAvailable under $start_gib GiB;"
over "$(psi)" "$start_psi" && refused+=" memory pressure some avg10 over $start_psi;"
for n in "${nodes[@]}"; do
    if [[ -n ${free_start[$n]:-} ]] && over "${free_start[$n]}" "$(gib "$(node_kb "$n" MemFree)")"; then
        refused+=" NUMA node $n MemFree under ${free_start[$n]} GiB;"
    fi
    if [[ -n ${pages_start[$n]:-} ]] && ! over "${pages_start[$n]}" "$(gib "$(node_kb "$n" FilePages)")"; then
        refused+=" NUMA node $n file pages at ${pages_start[$n]} GiB or more;"
    fi
done
if [[ $refused ]]; then
    echo "NOT STARTED:$refused" >> "$log"
    exit 3
fi
start_stamp=$(date -u +%FT%T)
if [[ $decode_log ]]; then
    read -r base base_n <<< "$(decode_median "$(date -u -d "$start_stamp 10 minutes ago" +%FT%T)" "$start_stamp")"
    echo "decode median of the ten minutes before: $base tok/s over $base_n samples" | tee -a "$log" "$dec"
fi
declare -A free_at_start
for n in "${nodes[@]}"; do
    free_at_start[$n]=$(node_kb "$n" MemFree)
done
declare -A free pages

# The command runs in a session of its own where setsid(1) exists, and writes its session id
# (the session leader's pid) to session_file: so it is known even once it has ended.
session_file=
# The command and the guards start with the lock's descriptor closed: nothing of the job can
# hold the lock past its end.
if command -v setsid >/dev/null; then
    session_file=$(mktemp "$dir/.$name.session.XXXXXX")
    setsid --wait --fork sh -c 'echo "$$" > "$1"; shift; exec "$@"' sh "$session_file" "$@" \
        >> "$log" 2>&1 9>&- &
    own_session=1
else
    "$@" >> "$log" 2>&1 9>&- &
    own_session=
fi
jobpid=$!
# session: the command's own session, where it has one; end_command: that session, or the command
session() { cat "$session_file" 2>/dev/null | head -n 1; }
# pause SECONDS: a sleep that TERM reaches, so no sleep of a guard outlives the job
pause() {
    local sleeper
    sleep "$1" &
    sleeper=$!
    trap 'kill "$sleeper" 2>/dev/null; exit 0' TERM
    wait "$sleeper"
    trap - TERM
}
end_command() {
    local sid= i
    if [[ $own_session ]]; then
        for i in {1..20}; do
            sid=$(session)
            [[ $sid ]] && break
            sleep 0.1
        done
    fi
    if [[ $sid ]]; then
        kill -KILL -- "-$sid" 2>/dev/null
        for i in {1..50}; do
            (( $(pgrep -s "$sid" | wc -l) == 0 )) && break
            sleep 0.1
        done
    else
        kill -KILL "$jobpid" 2>/dev/null
    fi
}
# stop DESCRIPTION: what a guard does; each guard runs in a subshell of its own
stop() {
    echo "$(date -u +%FT%TZ) GUARD: stopping $name: $1" >> "$log"
    echo "$1" > "$stopped"
    end_command
    exit 1
}
# signal: a signal meant for this script reaches the command too
signal() {
    end_command
    kill "$guard" ${decoder:+"$decoder"} 2>/dev/null
    exit 143
}

(
    high=0
    while :; do
        now=$(date -u +%FT%T)
        a=$(( $(mem) / 1048576 ))
        p=$(psi)
        line="$now MemAvailable_GiB=$a PSI_some_avg10=$p"
        for n in "${nodes[@]}"; do
            free[$n]=$(node_kb "$n" MemFree)
            pages[$n]=$(node_kb "$n" FilePages)
            line+=" node${n}_MemFree_GiB=$(gib "${free[$n]}") node${n}_FilePages_GiB=$(gib "${pages[$n]}")"
        done
        line+=$(scope_line)
        echo "$line" >> "$log"
        if [[ $relief ]] && (( a < relief_gib )); then
            echo "$now MemAvailable under $relief_gib GiB: $relief" >> "$log"
            bash -c "$relief" >> "$log" 2>&1
        fi
        if (( a < stop_gib )); then stop "MemAvailable under $stop_gib GiB"; fi
        if over "$p" "$stop_psi"; then high=$((high + 1)); else high=0; fi
        if (( high >= 2 )); then stop "memory pressure some avg10 over $stop_psi on two samples in a row"; fi
        for n in "${nodes[@]}"; do
            if [[ -n ${free_run[$n]:-} ]] && over "${free_run[$n]}" "$(gib "${free[$n]}")"; then
                stop "NUMA node $n MemFree under ${free_run[$n]} GiB"
            fi
            if [[ -n ${pages_run[$n]:-} ]] && over "$(gib "${pages[$n]}")" "${pages_run[$n]}"; then
                stop "NUMA node $n file pages over ${pages_run[$n]} GiB"
            fi
            if [[ -n ${node_drop[$n]:-} ]] &&
                over "$(awk -v a="${free_at_start[$n]}" -v b="${free[$n]}" 'BEGIN { print (a - b) / 1048576 }')" "${node_drop[$n]}"; then
                stop "NUMA node $n MemFree fell by more than ${node_drop[$n]} GiB"
            fi
        done
        pause 10
    done
) 9>&- &
guard=$!
decoder=
if [[ $decode_log ]]; then
    (
        low=0
        while :; do
            pause 60
            now=$(date -u +%FT%T)
            read -r m n <<< "$(decode_median "$(date -u -d "$now 10 minutes ago" +%FT%T)" "$now")"
            echo "$now decode_median_tok_s=$m samples=$n" >> "$dec"
            # a minute without a line tells nothing: it neither counts nor clears
            if [[ $base != none && $m != none ]]; then
                drop=$(awk -v x="$m" -v b="$base" 'BEGIN { print 100 * (1 - x / b) }')
                if over "$drop" "$decode_drop"; then
                    low=$((low + 1))
                else
                    low=0
                fi
            fi
            if (( low >= decode_minutes )); then
                stop "decode median $m tok/s over $decode_drop percent below $base for $decode_minutes minutes"
            fi
        done
    ) 9>&- &
    decoder=$!
fi
trap signal HUP TERM INT

wait "$jobpid"
status=$?
kill "$guard" ${decoder:+"$decoder"} 2>/dev/null
wait "$guard" ${decoder:+"$decoder"} 2>/dev/null
trap - HUP TERM INT
if [[ $own_session ]]; then
    sid=$(session)
    left=$(pgrep -s "$sid" | wc -l)
    if (( left > 0 )); then
        echo "$left processes of the command's session were still running after it: ended" >> "$log"
        end_command
        for _ in {1..50}; do
            left=$(pgrep -s "$sid" | wc -l)
            (( left == 0 )) && break
            sleep 0.1
        done
    fi
    echo "processes of the command left after it: $left" >> "$log"
    rm -f -- "$session_file"
fi
if [[ $after ]]; then
    echo "--- after: $after" >> "$log"
    bash -c "$after" >> "$log" 2>&1
fi
end_stamp=$(date -u +%FT%T)
state "end $name, exit $status" >> "$log"
if [[ $decode_log ]]; then
    read -r during during_n <<< "$(decode_median "$start_stamp" "$end_stamp")"
    echo "decode median during the job: $during tok/s over $during_n samples" | tee -a "$log" "$dec"
    if [[ $base != none && $during != none ]]; then
        drop=$(awk -v b="$base" -v d="$during" 'BEGIN { printf "%.0f", 100 * (1 - d / b) }')
        echo "decode drop during the job: $drop percent" | tee -a "$log" "$dec"
    fi
fi
if [[ -e $stopped ]]; then
    echo "JOB $name stopped by a limit ($(cat "$stopped")) $(date -u +%FT%TZ)" >> "$log"
    exit 149
fi
echo "JOB $name exit $status $(date -u +%FT%TZ)" >> "$log"
exit "$status"
