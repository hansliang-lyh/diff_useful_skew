#!/usr/bin/env bash
#
# scale_test.sh -- verify the time budget holds on the large stress testcases.
#
# The contest kills a testcase at 600 s INCLUDING file reading (spec sec. 6, rule 3), and
# testcase5-8 are 30-40x testcase4. This is the only regime where the budget logic is actually
# exercised: on testcase0-4 the epoch loops end on their epoch caps at ~141 s and no deadline binds.
#
# SAFE BY DESIGN: read-only on your inputs; the only thing it writes is inside ./scale_test_out/.
#
# Usage:
#   ./scale_test.sh                       # testcase5..8, default 570 s target
#   ./scale_test.sh testcase8             # one case
#   STARVE="30 60 120" ./scale_test.sh    # also force every deadline path at those limits

set -u
shopt -s nullglob

BIN=./cadd0037
HARD_LIMIT=600
OUT=scale_test_out
STARVE="${STARVE:-}"

DIRS=( "$@" )
[ ${#DIRS[@]} -eq 0 ] && DIRS=( testcase5 testcase6 testcase7 testcase8 )

mkdir -p "$OUT"

# ---- preflight -------------------------------------------------------------------------------
missing=0
for d in "${DIRS[@]}"; do
    d="${d%/}"
    if [ ! -d "$d" ]; then
        echo "MISSING: $d/ does not exist"; missing=1; continue
    fi
    # An unmaterialized Git-LFS pointer is ~130 bytes of text starting with "version https://git-lfs"
    for f in clk_tree.structure buf.lib SS_delay.rpt FF_delay.rpt; do
        if [ ! -f "$d/$f" ]; then
            echo "MISSING: $d/$f"; missing=1
        elif head -c 40 "$d/$f" | grep -q 'git-lfs.github.com'; then
            echo "LFS POINTER (not materialized): $d/$f"; missing=1
        fi
    done
done
if [ "$missing" -ne 0 ]; then
    echo
    echo "Run 'git lfs pull' first -- testcase5-8 are stored with Git LFS."
    exit 1
fi

if [ ! -x "$BIN" ]; then
    echo "ERROR: $BIN not found / not executable. Build it first: make"
    exit 1
fi

# A stale binary is the trap here: `make` can fail (a full /tmp is enough) while this script happily
# benchmarks whatever was lying around, and every number it prints is then about the wrong code.
# Two independent checks, because either alone can be fooled.
stale=0
newest_src=$(find src makefile -type f \( -name '*.cpp' -o -name '*.h' -o -name makefile \) \
             -newer "$BIN" -print -quit 2>/dev/null)
if [ -n "$newest_src" ]; then
    echo "STALE BINARY: $newest_src is newer than $BIN"
    stale=1
fi
if ! strings "$BIN" | grep -q 'finalize_reserve_sec'; then
    echo "STALE BINARY: $BIN has no time-budget instrumentation (no 'finalize_reserve_sec' string)"
    stale=1
fi
if [ "$stale" -ne 0 ]; then
    echo
    echo "Run 'make' and make sure it SUCCEEDS before benchmarking. Refusing to time the wrong code."
    exit 1
fi

echo "binary    : $BIN  ($(stat -c %y "$BIN" 2>/dev/null | cut -d. -f1))"
echo "threads   : ${OMP_NUM_THREADS:-<default, capped at 16>}"
echo "limit     : ${TIME_LIMIT_SEC:-570} s target / ${HARD_LIMIT} s contest cliff"
echo "output    : $OUT/"
echo

# ---- the runs --------------------------------------------------------------------------------
printf "%-14s %-8s %-9s %-9s %-9s %-9s %-9s %s\n" \
    "case" "wall" "load" "reserve" "topology" "sizing" "finalize" "verdict"
printf "%-14s %-8s %-9s %-9s %-9s %-9s %-9s %s\n" \
    "----" "----" "----" "-------" "--------" "------" "--------" "-------"

fail=0
for d in "${DIRS[@]}"; do
    d="${d%/}"
    name=$(basename "$d")
    log="$OUT/$name.log"

    start=$(date +%s.%N)
    "$BIN" "$d" "$OUT/$name.structure" > "$log" 2>&1
    status=$?
    end=$(date +%s.%N)
    wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.1f", b-a}')

    # [TIME] stage=<name> status=<s> time_sec=<t> ...
    stage_time() { awk -v s="stage=$1" '$0 ~ /^\[TIME\]/ && $2 == s {
                       for (i=1;i<=NF;i++) if ($i ~ /^time_sec=/) { split($i,a,"="); v=a[2] } }
                   END { printf "%s", (v == "" ? "-" : v) }' "$log"; }
    reserve=$(awk '/^\[TIME\] stage=reserve/ {
                       for (i=1;i<=NF;i++) if ($i ~ /^finalize_reserve_sec=/) { split($i,a,"="); v=a[2] } }
                   END { printf "%s", (v == "" ? "-" : v) }' "$log")

    legal=$(grep -oE '\[legal\] OK|\[ILLEGAL\]' "$log" | head -1)

    verdict="OK"
    over=$(awk -v w="$wall" -v l="$HARD_LIMIT" 'BEGIN{print (w >= l) ? 1 : 0}')
    if [ "$status" -ne 0 ];      then verdict="EXIT($status)"; fail=1
    elif [ "$over" -eq 1 ];      then verdict="OVER ${HARD_LIMIT}s -- SCORES ZERO"; fail=1
    elif [ "$legal" != "[legal] OK" ]; then verdict="ILLEGAL OUTPUT"; fail=1
    fi

    printf "%-14s %-8s %-9s %-9s %-9s %-9s %-9s %s\n" \
        "$name" "${wall}s" "$(stage_time load)" "$reserve" \
        "$(stage_time topology)" "$(stage_time sizing)" "$(stage_time finalize)" "$verdict"
done

# ---- what to look at -------------------------------------------------------------------------
echo
echo "per-stage schedule:"
for d in "${DIRS[@]}"; do
    d="${d%/}"; name=$(basename "$d")
    [ -f "$OUT/$name.log" ] || continue
    echo "  --- $name"
    grep -E '^\[TIME\]' "$OUT/$name.log" | sed 's/^/    /'
done

# ---- forced starvation -----------------------------------------------------------------------
# The 570 s path on a case that fits exercises none of the new guards. Shrinking the limit is what
# drives every stage into its deadline: cleanup and area recovery skip first, then sizing shrinks,
# then topology, and the epoch loops stop on admission control rather than on the epoch cap.
if [ -n "$STARVE" ]; then
    echo
    echo "forced starvation (each run must finish within its own TIME_LIMIT_SEC):"
    printf "  %-14s %-8s %-8s %-8s %s\n" "case" "limit" "wall" "over?" "legal"
    for d in "${DIRS[@]}"; do
        d="${d%/}"; name=$(basename "$d")
        for lim in $STARVE; do
            slog="$OUT/${name}.starve${lim}.log"
            start=$(date +%s.%N)
            TIME_LIMIT_SEC="$lim" "$BIN" "$d" "$OUT/${name}.starve${lim}.structure" \
                > "$slog" 2>&1
            end=$(date +%s.%N)
            wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.1f", b-a}')
            # Allow 1 s of slop: the limit is a target, the process still has to unwind and exit.
            over=$(awk -v w="$wall" -v l="$lim" 'BEGIN{print (w > l+1) ? "YES" : "no"}')
            [ "$over" = "YES" ] && fail=1
            legal=$(grep -oE '\[legal\] OK|\[ILLEGAL\]' "$slog" | head -1)
            printf "  %-14s %-8s %-8s %-8s %s\n" "$name" "${lim}s" "${wall}s" "$over" "${legal:-?}"
        done
    done
fi

echo
echo "logs      : $OUT/<case>.log"
echo "outputs   : $OUT/<case>.structure   (feed to the official checker to confirm legality)"
if [ "$fail" -ne 0 ]; then
    echo
    echo "FAIL: at least one run exceeded its limit, exited nonzero, or produced an illegal tree."
    exit 1
fi
echo "PASS"
