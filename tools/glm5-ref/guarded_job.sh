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
#                         memory lines. A capped job names a node's stop limit with --cap-room,
#                         not with --free.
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
#   --pressure-of CMD     a shell command that prints the path of the memory.pressure file of the
#                         work that must not be slowed, found at run time (for example from the
#                         server's process). A job with a memory cap needs it: a job at its high
#                         limit stalls on that limit, which the system-wide pressure counts, so a
#                         capped job is judged by that work's pressure instead and is not started
#                         when the file is not found. Both pressures are logged at every sample.
#   --node N[:GIB]        a NUMA node whose MemFree and FilePages are logged every ten seconds;
#                         with GIB, stopped when its MemFree has fallen by more than GIB GiB
#                         since the start
#   --free NODE A B       node NODE (watched from here on): not started under A GiB of MemFree,
#                         stopped under B. For a job without a memory cap
#   --cap-room NODE B     node NODE (watched from here on), for a job with a memory cap: stopped
#                         under B GiB of MemFree, and started only when its MemFree is at least
#                         the cap plus B plus a margin of 10 GiB, so the job can fill its cap and
#                         still leave the stop limit and the margin. Another cap or stop limit
#                         moves the start limit with it
#   --file-pages NODE A B node NODE (watched from here on): not started with A GiB of file pages
#                         or more, stopped over B
#   --decode-log CMD      a shell command that prints the log of the work that must not be slowed,
#                         for example "sudo -n tail -c 8000000 /var/log/<file>". Read every minute.
#                         Its lines are stamped with a leading UTC timestamp, YYYY-MM-DDTHH:MM:SS,
#                         as container logs are, and carry "id <slot>". A decoding slot's progress
#                         line ("n_gen = N ... tg_3s = T") gives that slot's tokens per second over
#                         its last three seconds: a minute's sum is the sum over the slots that
#                         reported of the slot's mean tg_3s, its mean the mean over its progress
#                         lines. A completion line ("eval time = ...", not "prompt eval time")
#                         gives a finished generation's tokens per second.
#   --decode-drop PCT     the baseline holds the medians, over the minutes of the ten before the
#                         job that have progress lines, of the sum and of the mean. Once a minute
#                         the job is judged on the window that ends now: the last ten minutes, or
#                         the time since the job started when that is shorter. It is stopped when
#                         the window's median sum and its median mean are both under 100 - PCT
#                         percent of their baselines (a load change moves one of them, a slowdown
#                         both), or the completion median is while the slots a minute are the
#                         same, on --decode-minutes samples in a row, and never before three
#                         minutes with a progress line in the window. A job that ends with fewer
#                         is logged as too short to judge (default 20)
#   --decode-minutes N    (default 1)
#   --detach              NAME is a new tmux session that runs the job, not this shell
# NAME.log gets the state before and after, COMMAND's output and, every ten seconds, MemAvailable,
# the memory pressure, each watched node's MemFree and FilePages and the scope's own accounting.
# When COMMAND has ended, whatever it started and is still running is ended and counted in the
# log, --after runs, and the state is written again. A NAME that has a log already is refused:
# every job keeps its own. COMMAND runs in a session of its own where setsid(1) exists.
# A blind spot of the decode rule: one deep-context generation that starts while the job runs
# slows both the sum and the mean, because a slot decodes slower the deeper its context. The
# minutes' n_gen_max shows it, and a report of such a stop says so.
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
dir=. lock= under= after= relief= decode_log= pressure_of= detach=
quiet_minutes=0 start_gib=60 relief_gib=60 stop_gib=20 start_psi=5 stop_psi=5
decode_drop=20 decode_minutes=1 memory_high=
margin_gib=10
declare -A watched node_drop free_start free_run free_capped pages_start pages_run
free_given=()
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
# cap_room NODE B OPTION: node NODE (watched from here on): under a memory cap, stopped under B GiB
# of MemFree; the start limit is derived where the start is judged
cap_room() {
    [[ -n ${2:-} && $1 =~ ^[0-9]+$ ]] || { echo "$3 needs a node and a number of GiB" >&2; exit 2; }
    amount "$3" "$2"
    watch "$1"
    printf -v "free_run[$1]" '%s' "$2"
    free_capped[$1]=1
    pass+=("$3" "$1" "$2")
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
        --pressure-of) take pressure_of "${2-}" "$1"; shift 2 ;;
        --start-gib) take start_gib "${2-}" "$1"; whole "$1" "$start_gib"; shift 2 ;;
        --relief-gib) take relief_gib "${2-}" "$1"; whole "$1" "$relief_gib"; shift 2 ;;
        --stop-gib) take stop_gib "${2-}" "$1"; whole "$1" "$stop_gib"; shift 2 ;;
        --start-psi) take start_psi "${2-}" "$1"; amount "$1" "$start_psi"; shift 2 ;;
        --stop-psi) take stop_psi "${2-}" "$1"; amount "$1" "$stop_psi"; shift 2 ;;
        --node) node "${2-}" "$1"; shift 2 ;;
        --free) limit free "${2-}" "${3-}" "${4-}" "$1"; free_given+=("${2-}"); shift 4 ;;
        --cap-room) cap_room "${2-}" "${3-}" "$1"; shift 3 ;;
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
# the start limit of a capped job follows from its cap: --cap-room, never --free
if [[ $memory_high ]]; then
    if [[ ! $memory_high =~ ^[0-9]+([.][0-9]+)?[KMGT]?B?$ ]]; then
        echo "--memory-high takes a size like 512M or 50G, not $memory_high" >&2
        exit 2
    fi
    if ((${#free_given[@]})); then
        echo "under a memory cap the start limit follows from the cap: --cap-room NODE STOP, not --free" >&2
        exit 2
    fi
    capped_nodes=1
else
    for n in "${nodes[@]}"; do
        if [[ -n ${free_capped[$n]:-} ]]; then
            echo "--cap-room is for a job with a memory cap (--memory-high)" >&2
            exit 2
        fi
    done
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
# watched_pressure: the memory.pressure of the work that must not be slowed, when its path is
# asked for. A capped job is judged by it, so it has to be there before anything starts.
watched_pressure=
if [[ $pressure_of ]]; then
    watched_pressure=$(bash -c "$pressure_of" 2>/dev/null | head -n 1)
fi
if [[ $memory_high && ! -r $watched_pressure ]]; then
    echo "NOT STARTED: a job with a memory cap is judged by the memory.pressure of the work that must not be slowed, and --pressure-of did not find it ('${watched_pressure:-nothing}')" >> "$log"
    exit 3
fi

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
# watched_psi: the some avg10 of the watched work's memory.pressure, nothing when it is not there
watched_psi() { awk '/^some/ { sub("avg10=", "", $2); print $2 }' "$watched_pressure" 2>/dev/null; }
# judged_psi: what the job is judged by: the watched work's pressure under a cap, the system's
# without one
judged_psi() {
    if [[ $memory_high ]]; then
        watched_psi
    else
        psi
    fi
}
# node_kb N COUNTER: a counter of a NUMA node's meminfo, in kB; gib KIB: the same in GiB
node_kb() { awk -v n="$1" -v c="$2" '$1 == "Node" && $2 == n && $3 == c ":" { print $4 }' "/sys/devices/system/node/node$1/meminfo"; }
gib() { awk -v kb="$1" 'BEGIN { printf "%.2f", kb / 1048576 }'; }
# gib_of SIZE: a size as systemd takes it (a number, then K, M, G or T as powers of 1024, an
# optional B) in GiB
gib_of() {
    awk -v s="$1" 'BEGIN {
        u = toupper(substr(s, length(s)))
        if (u == "B") { s = substr(s, 1, length(s) - 1); u = toupper(substr(s, length(s))) }
        n = s
        if (u ~ /^[KMGT]$/) n = substr(s, 1, length(s) - 1)
        else u = ""
        v = n + 0
        if (u == "K") v /= 1048576
        else if (u == "M") v /= 1024
        else if (u == "T") v *= 1024
        printf "%.4g", v
    }'
}
# start_limit NODE: the MemFree a node needs for the job to start: the cap, the node's stop limit
# and the margin for a capped job, the number given with --free otherwise
start_limit() {
    if [[ -n ${free_capped[$1]:-} ]]; then
        awk -v cap="$(gib_of "$memory_high")" -v stop="${free_run[$1]}" -v margin="$margin_gib" 'BEGIN { printf "%.4g", cap + stop + margin }'
    else
        echo "${free_start[$1]}"
    fi
}
# over A B: is A over B, as decimal numbers
over() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a > b) }'; }
# decode_stats SINCE UNTIL MODE: what the server's log says of the time in [SINCE, UNTIL).
#   minutes  one line per minute with a progress line: "HH:MM progress_lines=N sum=S mean=M
#            n_gen_max=X completion_lines=C completion_median=CM slots=CS"
#   summary  "progress_minutes=P sum=S mean=M n_gen_max=X completion_lines=CL
#            completion_median=CM slots_a_minute=SL": the medians over the minutes with lines
# A minute's sum is the sum over its slots of the slot's mean tg_3s, its mean the mean over its
# progress lines; completion_median is the median tokens per second of the generations finished.
# What is missing reads none.
decode_stats() {
    bash -c "$decode_log" 2>/dev/null |
        awk -v a="$1" -v b="$2" -v mode="$3" '
            function number(i) {
                v = $(i + 2)
                gsub(/[^0-9.]/, "", v)
                return v + 0
            }
            function median(arr, n, i, j, x) {
                for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++)
                    if (arr[i] > arr[j]) { x = arr[i]; arr[i] = arr[j]; arr[j] = x }
                return arr[int((n + 1) / 2)]
            }
            substr($1, 1, 19) >= a && substr($1, 1, 19) < b {
                m = substr($1, 12, 5)
                slot = ""
                for (i = 1; i < NF; i++) if ($i == "id") { slot = $(i + 1); break }
                if ($0 ~ /tg_3s/) {
                    for (i = 1; i < NF; i++) {
                        if ($i == "n_gen") ng = number(i)
                        if ($i == "tg_3s") t3 = number(i)
                    }
                    pl[m]++
                    lsum[m] += t3
                    if (!((m, slot) in slot_seen)) {
                        slot_seen[m, slot] = 1
                        slot_of[m, ++ns[m]] = slot
                    }
                    slot_lines[m, slot]++
                    slot_sum[m, slot] += t3
                    if (ng > nmax[m]) nmax[m] = ng
                    if (!(m in has_progress)) {
                        has_progress[m] = 1
                        progress_minutes[++npm] = m
                    }
                } else if ($0 ~ / eval time = / && $0 !~ /prompt eval time/) {
                    cv[m, ++cl[m]] = $(NF - 3) + 0
                    if (!((m, slot) in completion_slot_seen)) {
                        completion_slot_seen[m, slot] = 1
                        cs[m]++
                    }
                    if (!(m in has_completion)) {
                        has_completion[m] = 1
                        completion_minutes[++ncm] = m
                    }
                }
            }
            END {
                for (k = 1; k <= npm; k++) {
                    m = progress_minutes[k]
                    for (j = 1; j <= ns[m]; j++) {
                        sl = slot_of[m, j]
                        sum[m] += slot_sum[m, sl] / slot_lines[m, sl]
                    }
                    mean[m] = lsum[m] / pl[m]
                    sums[k] = sum[m]
                    means[k] = mean[m]
                    if (nmax[m] > nmax_all) nmax_all = nmax[m]
                }
                for (k = 1; k <= ncm; k++) {
                    m = completion_minutes[k]
                    for (j = 1; j <= cl[m]; j++) {
                        one[j] = cv[m, j]
                        all[++ncl] = cv[m, j]
                    }
                    cmed[m] = median(one, cl[m])
                    slot_counts[k] = cs[m]
                }
                if (mode == "minutes") {
                    for (k = 1; k <= npm; k++) {
                        m = progress_minutes[k]
                        printf "%s progress_lines=%d sum=%.2f mean=%.2f n_gen_max=%d completion_lines=%d completion_median=%s slots=%d\n", \
                            m, pl[m], sum[m], mean[m], nmax[m], cl[m], (cl[m] ? sprintf("%.2f", cmed[m]) : "none"), cs[m]
                    }
                } else {
                    printf "progress_minutes=%d sum=%s mean=%s n_gen_max=%d completion_lines=%d completion_median=%s slots_a_minute=%s\n", \
                        npm, (npm ? sprintf("%.2f", median(sums, npm)) : "none"), (npm ? sprintf("%.2f", median(means, npm)) : "none"), \
                        nmax_all, ncl, (ncl ? sprintf("%.2f", median(all, ncl)) : "none"), (ncm ? median(slot_counts, ncm) : "none")
                }
            }'
}
# decode_window NOW: "SINCE MINUTES" of the window that ends at NOW: the last ten minutes, or the
# time since the job started when that is shorter
decode_window() {
    local now_epoch since_epoch
    now_epoch=$(date -u -d "$1" +%s)
    since_epoch=$(( now_epoch - 600 ))
    (( since_epoch >= start_epoch )) || since_epoch=$start_epoch
    echo "$(date -u -d "@$since_epoch" +%FT%T) $(( (now_epoch - since_epoch + 59) / 60 ))"
}
# kv "key=value ..." KEY: the value, or none
kv() {
    local w
    for w in $1; do
        if [[ $w == "$2="* ]]; then
            echo "${w#*=}"
            return
        fi
    done
    echo none
}
# drop_of BEFORE NOW: how many percent NOW is under BEFORE
drop_of() { awk -v b="$1" -v x="$2" 'BEGIN { print 100 * (1 - x / b) }'; }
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
    if [[ $pressure_of ]]; then
        echo "watched memory pressure some: $(grep '^some' "$watched_pressure" 2>/dev/null || echo "not found: $watched_pressure")"
    fi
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
    [[ $memory_high ]] && for n in "${nodes[@]}"; do
        [[ -n ${free_capped[$n]:-} ]] && echo "room on node $n: stops under ${free_run[$n]} GiB of MemFree; needed $(start_limit "$n") GiB to start (the cap $memory_high, the stop limit, a margin of $margin_gib GiB)"
    done
    echo "command: $*"
} >> "$log" 2>&1
refused=
(( $(mem) >= start_gib * 1048576 )) || refused+=" MemAvailable under $start_gib GiB;"
judged=$(judged_psi)
if [[ -z $judged ]]; then
    refused+=" no memory pressure to judge by;"
elif over "$judged" "$start_psi"; then
    refused+=" memory pressure some avg10 over $start_psi;"
fi
for n in "${nodes[@]}"; do
    if [[ -n ${free_start[$n]:-} || -n ${free_capped[$n]:-} ]] &&
        over "$(start_limit "$n")" "$(gib "$(node_kb "$n" MemFree)")"; then
        refused+=" NUMA node $n MemFree under $(start_limit "$n") GiB;"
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
start_epoch=$(date -u -d "$start_stamp" +%s)
base_sum=none base_mean=none base_completion=none base_slots=none
if [[ $decode_log ]]; then
    s=$(decode_stats "$(date -u -d "$start_stamp 10 minutes ago" +%FT%T)" "$start_stamp" summary)
    base_sum=$(kv "$s" sum)
    base_mean=$(kv "$s" mean)
    base_completion=$(kv "$s" completion_median)
    base_slots=$(kv "$s" slots_a_minute)
    if [[ $base_sum == none ]]; then
        echo "decode of the ten minutes before: no progress line, so there is no baseline to judge by" | tee -a "$log" "$dec"
    else
        echo "decode of the ten minutes before: sum of tg_3s $base_sum and mean tg_3s $base_mean (medians over $(kv "$s" progress_minutes) minutes with progress lines, n_gen at most $(kv "$s" n_gen_max)); completion median $base_completion tok/s over $(kv "$s" completion_lines) lines at $base_slots slots a minute" | tee -a "$log" "$dec"
    fi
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
        w=$(watched_psi)
        line="$now MemAvailable_GiB=$a PSI_some_avg10=$p"
        [[ $pressure_of ]] && line+=" watched_PSI_some_avg10=${w:-none}"
        q=$p
        [[ $memory_high ]] && q=$w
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
        if [[ -n $q ]] && over "$q" "$stop_psi"; then high=$((high + 1)); else high=0; fi
        if (( high >= 2 )); then
            if [[ $memory_high ]]; then
                stop "the watched work's memory pressure some avg10 over $stop_psi on two samples in a row"
            fi
            stop "memory pressure some avg10 over $stop_psi on two samples in a row"
        fi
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
        samples=0
        logged_from=$start_epoch
        while :; do
            pause 60
            samples=$((samples + 1))
            now=$(date -u +%FT%T)
            now_epoch=$(date -u -d "$now" +%s)
            # the minutes that are over since the sample before, each as it was
            minute_start=$(( now_epoch - now_epoch % 60 ))
            if (( minute_start > logged_from )); then
                passed=$(decode_stats "$(date -u -d "@$logged_from" +%FT%T)" "$(date -u -d "@$minute_start" +%FT%T)" minutes)
                if [[ -n $passed ]]; then
                    echo "$passed" | sed "s/^/$now minute /" >> "$dec"
                fi
                logged_from=$minute_start
            fi
            read -r since span <<< "$(decode_window "$now")"
            s=$(decode_stats "$since" "$now" summary)
            echo "$now window_of_${span}_minutes $s" >> "$dec"
            fallen=
            # no verdict before three samples and three minutes with a progress line in the window
            if (( samples >= 3 && $(kv "$s" progress_minutes) >= 3 )); then
                if [[ $base_sum != none ]] &&
                    over "$(drop_of "$base_sum" "$(kv "$s" sum)")" "$decode_drop" &&
                    over "$(drop_of "$base_mean" "$(kv "$s" mean)")" "$decode_drop"; then
                    fallen="the decoding slots slowed: sum of tg_3s $(kv "$s" sum) against $base_sum before and mean tg_3s $(kv "$s" mean) against $base_mean, over $(kv "$s" progress_minutes) minutes"
                elif [[ $(kv "$s" completion_lines) -gt 0 && $base_completion != none ]] &&
                    [[ $(kv "$s" slots_a_minute) == "$base_slots" ]] &&
                    over "$(drop_of "$base_completion" "$(kv "$s" completion_median)")" "$decode_drop"; then
                    fallen="the completion median $(kv "$s" completion_median) tok/s against $base_completion before at the same $base_slots slots a minute"
                fi
            fi
            if [[ $fallen ]]; then
                low=$((low + 1))
            else
                low=0
            fi
            if (( low >= decode_minutes )); then
                stop "$fallen, over $decode_drop percent"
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
    s=$(decode_stats "$start_stamp" "$(date -u +%FT%T)" summary)
    echo "decode during the job: sum of tg_3s $(kv "$s" sum) and mean tg_3s $(kv "$s" mean) (medians over $(kv "$s" progress_minutes) minutes with progress lines, n_gen at most $(kv "$s" n_gen_max)); completion median $(kv "$s" completion_median) tok/s over $(kv "$s" completion_lines) lines at $(kv "$s" slots_a_minute) slots a minute" | tee -a "$log" "$dec"
    if [[ $base_sum != none && $(kv "$s" progress_minutes) -gt 0 ]]; then
        echo "decode drop during the job: $(awk -v b="$base_sum" -v x="$(kv "$s" sum)" 'BEGIN { printf "%.0f", 100 * (1 - x / b) }') percent in the sum, $(awk -v b="$base_mean" -v x="$(kv "$s" mean)" 'BEGIN { printf "%.0f", 100 * (1 - x / b) }') percent in the mean, $(awk -v b="$base_completion" -v x="$(kv "$s" completion_median)" 'BEGIN { printf "%.0f", (b == "none" || x == "none") ? 0 : 100 * (1 - x / b) }') percent in the completion median (slots a minute $base_slots then $(kv "$s" slots_a_minute))" | tee -a "$log" "$dec"
    fi
    if [[ $base_sum == none ]]; then
        echo "decode verdict: not judged, there was no baseline" | tee -a "$log" "$dec"
    elif (( $(kv "$s" progress_minutes) < 3 )); then
        echo "decode verdict: too short to judge, $(kv "$s" progress_minutes) minutes with a progress line, three needed" | tee -a "$log" "$dec"
    elif [[ -e $stopped ]] && grep -q 'the decod' "$stopped"; then
        echo "decode verdict: stopped by the decode guard" | tee -a "$log" "$dec"
    else
        echo "decode verdict: within the limits" | tee -a "$log" "$dec"
    fi
fi
if [[ -e $stopped ]]; then
    echo "JOB $name stopped by a limit ($(cat "$stopped")) $(date -u +%FT%TZ)" >> "$log"
    exit 149
fi
echo "JOB $name exit $status $(date -u +%FT%TZ)" >> "$log"
exit "$status"
