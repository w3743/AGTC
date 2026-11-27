#!/usr/bin/env bash
set -u
python=/opt/agtc-brain-cuda/bin/python
folder=runs/selfgen_vehicle_v6

"$python" -B selfgen_vehicle_v6_study.py smoke > "$folder/smoke_final.log" 2>&1 || exit "$?"
run_suite() {
    suite=$1
    "$python" -B selfgen_vehicle_v6_study.py formal --suites "$suite" > "$folder/formal_$suite.log" 2>&1 ||
        return "$?"
    "$python" -B selfgen_vehicle_v6_adapt.py --suites "$suite" > "$folder/adapt_$suite.log" 2>&1
}
run_suite a &
a_pid=$!
run_suite b &
b_pid=$!
wait "$a_pid"
a_status=$?
wait "$b_pid"
b_status=$?
printf 'Suite A status %s\nSuite B status %s\n' "$a_status" "$b_status"
if [ "$a_status" -ne 0 ] || [ "$b_status" -ne 0 ]; then
    exit 1
fi
"$python" -B selfgen_vehicle_v6_audit.py > "$folder/audit.log" 2>&1 || exit "$?"
"$python" -B selfgen_vehicle_v6_native.py > "$folder/native.log" 2>&1 || exit "$?"
"$python" -B selfgen_vehicle_v6_report.py > "$folder/report.log" 2>&1 || exit "$?"
"$python" -B selfgen_vehicle_v6_verify.py > "$folder/verify.log" 2>&1

