#!/usr/bin/env bash
# Exercises guarded_job.sh on this machine: every limit and every path, one PASS or FAIL line per
# check, exit status 1 when one failed. Needs a Linux machine with tmux and setsid; the checks of
# the memory cap need passwordless sudo and systemd-run and are skipped without them. Takes about
# seven minutes: the decode checks wait for the guard's minute samples. Leaves nothing behind.
#
# usage: tools/glm5-ref/guarded_job_checks.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.." || exit 2
G=$here/guarded_job.sh
T=$(mktemp -d)
mkdir -p "$T/tmux"
cleanup() {
    pkill -f "^sleep 300[.]4242$" 2>/dev/null
    pkill -f "^sleep (400|215)[.]19$" 2>/dev/null
    pkill -f "^sleep 40$" 2>/dev/null
    if command -v tmux >/dev/null; then
        TMUX_TMPDIR="$T/tmux" tmux kill-server 2>/dev/null
    fi
    rm -rf -- "$T"
}
trap cleanup EXIT
failed=0
# a prefix's nice adds to the nice of whoever runs these checks, and nice ends at 19
own_nice=$(nice)
nice_after() { local n=$(( own_nice + $1 )); (( n > 19 )) && n=19; echo "$n"; }
# check NAME SHELL-TEST
check() {
    if eval "$2"; then
        echo "PASS $1"
    else
        echo "FAIL $1"
        failed=1
    fi
}

bash -n "$G"
check "syntax" "[[ $? == 0 ]]"
$G --help > "$T/help.txt" 2>&1
check "help prints the usage and the blind spot" \
    "grep -q 'usage: tools/glm5-ref/guarded_job.sh' '$T/help.txt' && grep -q -- '--file-pages NODE A B' '$T/help.txt' && grep -q 'A blind spot of the decode rule' '$T/help.txt'"

$G --dir "$T" --memory-high 50G --pressure-of 'echo /proc/pressure/memory' --free 0 1 0 t-free-capped -- true > "$T/free-capped.out" 2>&1; s=$?
check "room: a capped job takes --cap-room, not --free (exit 2)" \
    "[[ $s == 2 ]] && grep -q 'under a memory cap the start limit follows from the cap' '$T/free-capped.out'"
$G --dir "$T" --cap-room 0 15 t-room-uncapped -- true > "$T/room-uncapped.out" 2>&1; s=$?
check "room: --cap-room needs a memory cap (exit 2)" \
    "[[ $s == 2 ]] && grep -q -- '--cap-room is for a job with a memory cap' '$T/room-uncapped.out'"
$G --dir "$T" --memory-high 50x --pressure-of 'echo /proc/pressure/memory' --cap-room 0 15 t-cap-size -- true > "$T/cap-size.out" 2>&1; s=$?
check "room: a cap that is not a size is refused (exit 2)" "[[ $s == 2 ]] && grep -q 'takes a size like 512M or 50G' '$T/cap-size.out'"
$G --dir "$T" --free 0 999999 0 t-notstarted -- true > "$T/notstarted.out" 2>&1; s=$?
check "not started without a node's room (exit 3)" \
    "[[ $s == 3 ]] && grep -q 'NOT STARTED: NUMA node 0 MemFree under 999999 GiB' '$T/t-notstarted.log'"
$G --dir "$T" --file-pages 0 0 1 t-notclean -- true > "$T/notclean.out" 2>&1; s=$?
check "not started with file pages on a node (exit 3)" \
    "[[ $s == 3 ]] && grep -q 'NUMA node 0 file pages at 0 GiB or more' '$T/t-notclean.log'"

$G --dir "$T" --lock "$T/lock" --under 'nice -n 10' --after 'echo cleaned; nice' --node 0:4 \
    --free 0 1 0 --file-pages 0 100000 200000 \
    t-basic -- sh -c 'echo hello; nice; sleep 2; echo bye' > "$T/basic.out" 2>&1; s=$?
check "basic job exit 0" "[[ $s == 0 ]]"
check "under: the command ran 10 nicer than these checks" "grep -A1 '^hello' '$T/t-basic.log' | grep -qx \"$(nice_after 10)\""
check "ten-second lines carry the node's MemFree and FilePages" \
    "grep -q 'MemAvailable_GiB=.*PSI_some_avg10=.*node0_MemFree_GiB=[0-9.]* node0_FilePages_GiB=[0-9.]*' '$T/t-basic.log'"
check "state before and after with the node's counters" \
    "grep -q '^NUMA node 0: MemFree: [0-9]* kB FilePages: [0-9]* kB' '$T/t-basic.log'"
check "nothing of the command left, counted" "grep -q '^processes of the command left after it: 0' '$T/t-basic.log'"
check "end and exit lines" \
    "grep -q '^--- end t-basic, exit 0' '$T/t-basic.log' && grep -q '^JOB t-basic exit 0' '$T/t-basic.log'"

$G --dir "$T" t-basic -- true > "$T/twice.out" 2>&1; s=$?
check "a name with a log is refused (exit 2)" "[[ $s == 2 ]]"
$G --dir > "$T/novalue.out" 2>&1; s=$?
check "option without a value (exit 2)" "[[ $s == 2 ]] && grep -q 'needs a value' '$T/novalue.out'"
$G --free 0 x 0 t-x -- true > "$T/noamount.out" 2>&1; s=$?
check "non-numeric amount (exit 2)" "[[ $s == 2 ]] && grep -q 'number of GiB' '$T/noamount.out'"
$G --node x t-x -- true > "$T/nonode.out" 2>&1; s=$?
check "non-numeric node (exit 2)" "[[ $s == 2 ]] && grep -q 'node number' '$T/nonode.out'"
$G --node 1:x t-x -- true > "$T/nonodegib.out" 2>&1; s=$?
check "non-numeric node drop (exit 2)" "[[ $s == 2 ]] && grep -q 'number of GiB' '$T/nonodegib.out'"
$G 'bad name' -- true > "$T/badname.out" 2>&1; s=$?
check "name with a space (exit 2)" "[[ $s == 2 ]]"

$G --dir "$T" --free 0 0 999999 --relief 'echo relieved' --relief-gib 999998 --after 'echo after-a-stop' \
    t-stop -- sh -c 'sleep 60; echo should-not-print' > "$T/stop.out" 2>&1; s=$?
check "guard stop (exit 149)" \
    "[[ $s == 149 ]] && grep -q 'stopped by a limit (NUMA node 0 MemFree under 999999 GiB)' '$T/t-stop.log'"
check "relief ran before the stop" \
    "grep -q 'under 999998 GiB: echo relieved' '$T/t-stop.log' && grep -q '^relieved' '$T/t-stop.log'"
check "the command was killed, the after command ran" \
    "! grep -q '^should-not-print' '$T/t-stop.log' && grep -q '^after-a-stop' '$T/t-stop.log'"
$G --dir "$T" --file-pages 0 100000 0 t-pages -- sh -c 'sleep 30' > "$T/pages.out" 2>&1; s=$?
check "guard stop on a node's file pages (exit 149)" \
    "[[ $s == 149 ]] && grep -q 'NUMA node 0 file pages over 0 GiB' '$T/t-pages.log'"

# the pressure a job is judged by: the watched work's under a memory cap, the system's without
printf 'some avg10=9.99 avg60=0.00 avg300=0.00 total=0\n' > "$T/pressure"
$G --dir "$T" --pressure-of "echo $T/pressure" t-watched -- sh -c 'sleep 12' > "$T/watched.out" 2>&1; s=$?
check "pressure: without a cap the watched work's pressure is logged and does not stop the job (exit 0)" \
    "[[ $s == 0 ]] && grep -q 'PSI_some_avg10=.*watched_PSI_some_avg10=9.99' '$T/t-watched.log'"
$G --dir "$T" --memory-high 50G t-cap-nopressure -- true > "$T/cap-nopressure.out" 2>&1; s=$?
check "pressure: a capped job is not started without the watched work's pressure (exit 3)" \
    "[[ $s == 3 ]] && grep -q 'NOT STARTED: a job with a memory cap is judged by the memory.pressure' '$T/t-cap-nopressure.log'"
$G --dir "$T" --memory-high 50G --pressure-of false t-cap-nopressure2 -- true > "$T/cap-nopressure2.out" 2>&1; s=$?
check "pressure: a capped job is not started when that pressure is not found (exit 3)" \
    "[[ $s == 3 ]] && grep -q 'did not find it' '$T/t-cap-nopressure2.log'"

# the command leaves a process behind on purpose: it is ended and counted
$G --dir "$T" t-leftover -- sh -c 'sleep 40 & echo started-one' > "$T/leftover.out" 2>&1; s=$?
check "a process the command left is ended and counted" \
    "[[ $s == 0 ]] && grep -q '^started-one' '$T/t-leftover.log' && grep -q '^1 processes of the command.s session were still running after it: ended' '$T/t-leftover.log' && grep -q '^processes of the command left after it: 0' '$T/t-leftover.log'"
check "no sleeper of the leftover test remains" '[[ -z "$(pgrep -f "^sleep 40$")" ]]'

# quiet minutes: a job that ended 50 s ago makes a job that asks for one quiet minute wait
printf -- '--- end old, exit 0 %sZ\n' "$(date -u -d '50 seconds ago' +%FT%TZ)" > "$T/t-old.log"
t0=$(date +%s)
$G --dir "$T" --quiet-minutes 1 t-quiet -- true > "$T/quiet.out" 2>&1; s=$?
check "quiet minutes: waited for the rest of the minute" \
    "[[ $s == 0 && $(( $(date +%s) - t0 )) -ge 8 ]] && grep -q 'waiting: the last job here ended or was stopped at' '$T/t-quiet.log'"

# the lock is the job's alone and only while it lives: free the moment a job ended, though its
# guards were in a minute-long sleep
$G --dir "$T" --lock "$T/lock2" --decode-log true t-lockfree -- sh -c 'sleep 2' > "$T/lockfree.out" 2>&1; s=$?
flock -n "$T/lock2" true; free_now=$?
check "lock: free the moment the job ended, with a decoder mid-sleep" \
    "[[ $s == 0 && $free_now == 0 ]] && grep -q 'processes of the command left after it: 0' '$T/t-lockfree.log'"

# decode: a fake server log. Eleven minutes of lines; those stamped after the flag appeared answer
# AFTER. Every decoding slot prints a progress line every three seconds and finishes a generation
# a minute; BEFORE is P_SLOTS slots at P_SPEED tok/s, AFTER A_SLOTS slots at A_SPEED, with the
# finished generations at A_COMPLETION tok/s.
cat > "$T/fakelog.sh" <<'EOF'
#!/usr/bin/env bash
# fakelog.sh P_SLOTS P_SPEED A_SLOTS A_SPEED A_COMPLETION FLAG
now=$(date +%s)
minute=$(( now - now % 60 ))
gen=0
for k in $(seq 0 10); do
    for j in $(seq 0 19); do
        stamp_epoch=$(( minute - k * 60 + j * 3 ))
        slots=$1
        speed=$2
        completion=$2
        if [[ -e $6 && $stamp_epoch -ge $(stat -c %Y "$6") ]]; then slots=$3; speed=$4; completion=$5; fi
        stamp=$(date -u -d "@$stamp_epoch" +%FT%T)
        for id in $(seq 1 "$slots"); do
            gen=$(( gen + 1 ))
            echo "$stamp.000000000Z stderr F 0.0 I slot print_timing: id $id | task $gen | n_gen = $(( gen * 7 )), tg = $speed t/s, tg_3s = $speed t/s"
            if (( j == 15 )); then
                echo "$stamp.000000000Z stderr F 0.0 I slot print_timing: id $id | task $gen |        eval time =  20000.00 ms /  400 tokens (  50.00 ms per token,   $completion tokens per second)"
            fi
        done
    done
done
EOF
chmod +x "$T/fakelog.sh"
$G --dir "$T" --decode-log "$T/fakelog.sh 1 40 1 20 20 $T/flag0" t-decode-short -- sh -c 'sleep 3' > "$T/decode-short.out" 2>&1; s=$?
check "decode: the baseline line names the sum, the mean and the completion median" \
    "[[ $s == 0 ]] && grep -q 'decode of the ten minutes before: sum of tg_3s 40.00 and mean tg_3s 40.00 (medians over' '$T/t-decode-short.log' && grep -q 'completion median 40.00 tok/s over .* lines at 1 slots a minute' '$T/t-decode-short.log'"
check "decode: a job too short to judge says so" \
    "grep -q 'decode verdict: too short to judge, [0-2] minutes with a progress line, three needed' '$T/t-decode-short.log'"
$G --dir "$T" --decode-log true t-decode-none -- sh -c 'sleep 2' > "$T/decode-none.out" 2>&1; s=$?
check "decode: without a baseline there is no verdict" \
    "[[ $s == 0 ]] && grep -q 'no progress line, so there is no baseline' '$T/t-decode-none.log' && grep -q 'decode verdict: not judged, there was no baseline' '$T/t-decode-none.log'"

# three jobs at once, each judged on the minutes since its start: the sum and the mean both
# fall; more slots each slower move only the mean; the finished generations slow while the slots
# decode as before
$G --dir "$T" --decode-log "$T/fakelog.sh 1 40 1 20 20 $T/flagb" t-decode-both -- sh -c "sleep 1; touch $T/flagb; sleep 400.19" > "$T/decode-both.out" 2>&1 & pb=$!
$G --dir "$T" --decode-log "$T/fakelog.sh 1 40 2 24 24 $T/flagl" t-decode-load -- sh -c "sleep 1; touch $T/flagl; sleep 215.19" > "$T/decode-load.out" 2>&1 & pl=$!
$G --dir "$T" --decode-log "$T/fakelog.sh 1 40 1 40 20 $T/flagc" t-decode-completion -- sh -c "sleep 1; touch $T/flagc; sleep 400.19" > "$T/decode-completion.out" 2>&1 & pc=$!
wait "$pb"; sb=$?
wait "$pl"; sl=$?
wait "$pc"; sc=$?
check "decode: the sum and the mean both fallen stop the job at the third minute (exit 149)" \
    "[[ $sb == 149 ]] && grep -q 'GUARD: stopping t-decode-both: the decoding slots slowed: sum of tg_3s 20.00 against 40.00 before and mean tg_3s 20.00 against 40.00, over ' '$T/t-decode-both.log' && grep -q ', over 20 percent' '$T/t-decode-both.log'"
check "decode: a minute's line and the window's line carry the slots' speed and the completions" \
    "grep -q ' minute .* progress_lines=20 sum=20.00 mean=20.00 n_gen_max=[0-9]* completion_lines=1 completion_median=20.00 slots=1' '$T/decode-t-decode-both.log' && grep -q 'window_of_[0-9]*_minutes progress_minutes=[0-9]* sum=20.00 mean=20.00 n_gen_max=[0-9]* ' '$T/decode-t-decode-both.log'"
check "decode: more slots each slower is a load change, not a fall (exit 0, within the limits)" \
    "[[ $sl == 0 ]] && grep -q 'decode verdict: within the limits' '$T/t-decode-load.log' && grep -q 'decode drop during the job: -20 percent in the sum, 40 percent in the mean, 40 percent in the completion median (slots a minute 1 then 2)' '$T/t-decode-load.log'"
check "decode: the completion median fallen at the same slot count stops the job (exit 149)" \
    "[[ $sc == 149 ]] && grep -q 'the completion median 20.00 tok/s against 40.00 before at the same 1 slots a minute, over 20 percent' '$T/t-decode-completion.log'"

# signal: TERM to the script ends the command's session
$G --dir "$T" t-signal -- sh -c 'sleep 300.4242' > "$T/signal.out" 2>&1 &
script=$!
sleep 1.5
left=$(pgrep -f '^sleep 300[.]4242$' | wc -l)
kill -TERM "$script"
wait "$script"; s=$?
sleep 0.5
check "signal: the command was running, then ended with the script (exit 143)" "[[ $left -ge 1 && $s == 143 ]]"
check "signal: no sleeper left after the script ended" '[[ -z "$(pgrep -f "^sleep 300[.]4242$")" ]]'

# the cap: a job with --memory-high runs inside its own scope, as the user, under the prefix
if sudo -n true 2>/dev/null && command -v systemd-run >/dev/null; then
    # the system's own pressure file stands in for the watched work's: the same lines
    $G --dir "$T" --memory-high 50G --pressure-of 'echo /proc/pressure/memory' --under 'nice -n 5' --node 0 t-cap -- \
        sh -c 'echo "cap-run $(id -un) $(nice) $(cut -d: -f3 /proc/self/cgroup)"; sleep 12' > "$T/cap.out" 2>&1; s=$?
    check "cap: job exit 0 inside its scope, as this user, under the prefix" \
        "[[ $s == 0 ]] && grep -q \"^cap-run $(id -un) $(nice_after 5) /system.slice/fwe-t-cap.scope\" '$T/t-cap.log'"
    check "cap: the scope's own accounting is in the state and the ten-second lines" \
        "grep -q '^scope scope_file_GiB=' '$T/t-cap.log' && grep -q 'MemAvailable_GiB=.*scope_file_GiB=.*scope_mem_GiB=.*scope_high=' '$T/t-cap.log'"
    $G --dir "$T" --memory-high 900G --pressure-of 'echo /proc/pressure/memory' --cap-room 0 15 t-cap-room-big -- true > "$T/cap-room-big.out" 2>&1; s=$?
    check "room: a capped job is not started without the cap, the stop limit and the margin free (exit 3)" \
        "[[ $s == 3 ]] && grep -q 'NOT STARTED: NUMA node 0 MemFree under 925 GiB' '$T/t-cap-room-big.log'"
    $G --dir "$T" --memory-high 50G --pressure-of 'echo /proc/pressure/memory' t-cap -- true > "$T/captwice.out" 2>&1; s=$?
    check "cap: a name with a log is still refused (exit 2)" "[[ $s == 2 ]]"
    printf 'some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n' > "$T/pressure-cap"
    $G --dir "$T" --memory-high 50G --pressure-of "echo $T/pressure-cap" t-cap-pressure -- \
        sh -c "sleep 3; printf 'some avg10=9.99 avg60=0.00 avg300=0.00 total=0\\n' > $T/pressure-cap; sleep 40" > "$T/cap-pressure.out" 2>&1; s=$?
    check "cap: the watched work's pressure over 5 on two samples stops the job (exit 149)" \
        "[[ $s == 149 ]] && grep -q \"GUARD: stopping t-cap-pressure: the watched work's memory pressure some avg10 over 5 on two samples in a row\" '$T/t-cap-pressure.log'"
else
    echo "SKIP cap (no passwordless sudo and systemd-run here)"
fi

# detach: a tmux session of the job's name, on a tmux server of this test's own
if command -v tmux >/dev/null; then
    TMUX_TMPDIR="$T/tmux" $G --detach --dir "$T" --under 'nice -n 5' t-detach -- sh -c 'sleep 2; echo in-tmux; nice' > "$T/detach.out" 2>&1; s=$?
    for i in $(seq 1 60); do
        grep -q '^JOB t-detach' "$T/t-detach.log" 2>/dev/null && break
        sleep 0.5
    done
    check "detach returns at once (exit 0)" "[[ $s == 0 ]]"
    check "detach: the job ran in tmux, under the prefix" \
        "grep -q '^in-tmux' '$T/t-detach.log' && grep -A1 '^in-tmux' '$T/t-detach.log' | grep -qx \"$(nice_after 5)\" && grep -q '^JOB t-detach exit 0' '$T/t-detach.log'"
else
    echo "SKIP detach (no tmux here)"
fi

echo "CHECKS DONE: $failed failed"
exit "$failed"
