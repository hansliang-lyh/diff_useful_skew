#!/usr/bin/env bash
#
# run_all.sh -- run ./cadd0037 on every testcase and print score / legal / runtime.
#
# SAFE BY DESIGN (so you can scp it over and run it without worrying):
#   * READ-ONLY on your stuff. The ONLY thing it writes is inside ./run_all_out/.
#   * No rm, no mv, no overwriting your files, no git, no network.
#   * Does NOT build -- it uses the existing ./cadd0037 binary as-is.
#
# Usage:
#   ./run_all.sh                     # all ./testcase*/ and ./benchmark*/
#   ./run_all.sh testcase0 testcase4 # only the listed cases

set -u
shopt -s nullglob

BIN=./cadd0037
DIRS=( "$@" )
[ ${#DIRS[@]} -eq 0 ] && DIRS=( testcase*/ benchmark*/ )

OUT="run_all_out"
mkdir -p "$OUT"

if [ ! -x "$BIN" ]; then
    echo "ERROR: $BIN not found / not executable here. Build it first (make), or cd to its dir."
    exit 1
fi
if [ ${#DIRS[@]} -eq 0 ]; then
    echo "ERROR: no testcase dirs found (looked for ./testcase*/ and ./benchmark*/). Pass them explicitly:"
    echo "       ./run_all.sh <dir1> <dir2> ..."
    exit 1
fi

echo "binary : $BIN"
echo "output : $OUT/   (logs + optimized .structure files; nothing else is touched)"
echo
# Contest rule (spec sec. 6, rule 3): >10 min on a testcase scores ZERO for it. Flag anything that
# gets close, since the grading machine may well be slower than this one.
HARD_LIMIT=600
WARN_AT=580
overruns=0

printf "%-16s %-10s %-12s %-12s %-12s %-8s\n" \
    "testcase" "legal" "score" "setup TNS" "area" "time"
printf "%-16s %-10s %-12s %-12s %-12s %-8s\n" \
    "--------" "-----" "-----" "---------" "----" "----"

for d in "${DIRS[@]}"; do
    d="${d%/}"
    [ -d "$d" ] || continue
    name=$(basename "$d")
    log="$OUT/$name.log"

    SECONDS=0
    (
        "$BIN" "$d" "$OUT/$name.structure" ) > "$log" 2>&1
    status=$?
    t=$SECONDS

    legal=$(grep -oE '\[legal\] OK|\[ILLEGAL\]' "$log" | head -1)
    score=$(grep -oE 'score = [0-9.]+' "$log" | tail -1 | awk '{print $3}')
    # Read the final values from the init/final summary, not intermediate iterations.
    setup_tns=$(awk '$1 == "setup" && $2 == "TNS" { value=$4 } END { print value }' "$log")
    area=$(awk '$1 == "area" { value=$3 } END { print value }' "$log")
    if [ "$status" -ne 0 ]; then
        legal="ERROR($status)"
    fi

    mark=""
    if [ "$t" -ge "$HARD_LIMIT" ]; then
        mark=" <== OVER THE ${HARD_LIMIT}s LIMIT, SCORES ZERO"
        overruns=$((overruns + 1))
    elif [ "$t" -ge "$WARN_AT" ]; then
        mark=" <== within $((HARD_LIMIT - t))s of the limit"
    fi
    printf "%-16s %-10s %-12s %-12s %-12s %-8s%s\n" \
        "$name" "${legal:-?}" "${score:-?}" "${setup_tns:-?}" "${area:-?}" "${t}s" "$mark"
done


echo
echo "full logs   : $OUT/<case>.log"
echo "optimized   : $OUT/<case>.structure  (feed these to the official checker to confirm legality)"
if [ "$overruns" -gt 0 ]; then
    echo
    echo "FAIL: $overruns testcase(s) exceeded the ${HARD_LIMIT}s contest limit."
    exit 1
fi
