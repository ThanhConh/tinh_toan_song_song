#!/bin/bash
# Benchmark pWord2Vec+OpenBLAS vs noBLAS, threads 1-16
# OPENBLAS_NUM_THREADS=1 để tránh thread contention với OpenMP

set -e
cd "$(dirname "$0")"

CORPUS=16718843
ITER=5
TOTAL=$((CORPUS * ITER))
LOG_DIR=./results/throughput/openblas
mkdir -p "$LOG_DIR"

export OPENBLAS_NUM_THREADS=1

run_one() {
    local BINARY=$1
    local T=$2
    local TAG=$3
    local LOG="$LOG_DIR/${TAG}_t${T}.log"

    /usr/bin/time -f "ELAPSED=%e" \
        $BINARY -train data/text8 -output /dev/null \
            -size 300 -window 5 -negative 5 -sample 1e-4 \
            -threads $T -binary 0 -iter $ITER -min-count 5 -batch-size 11 \
        > "$LOG" 2>&1

    local ELAPSED
    ELAPSED=$(grep "ELAPSED=" "$LOG" | grep -oP 'ELAPSED=\K[\d.]+')
    local THRU
    THRU=$(awk "BEGIN {printf \"%.0f\", $TOTAL / $ELAPSED}")
    local THRU_M
    THRU_M=$(awk "BEGIN {printf \"%.4f\", $TOTAL / $ELAPSED / 1000000}")
    echo "  T=${T}  elapsed=${ELAPSED}s  throughput=${THRU} w/s  (${THRU_M} M w/s)"
    echo "threads=$T elapsed=$ELAPSED throughput=$THRU throughput_M=$THRU_M" \
        >> "$LOG_DIR/${TAG}_summary.log"
}

echo "================================================"
echo " pWord2Vec + OpenBLAS (OPENBLAS_NUM_THREADS=1)  "
echo "================================================"
> "$LOG_DIR/openblas_summary.log"
for T in 1 2 4 8 16; do
    echo -n "[OpenBLAS] T=$T  → "
    run_one ./pWord2Vec $T openblas
done

echo ""
echo "================================================"
echo " pWord2Vec noBLAS (plain SIMD loops)            "
echo "================================================"
> "$LOG_DIR/noblas_summary.log"
for T in 1 2 4 8 16; do
    echo -n "[noBLAS  ] T=$T  → "
    run_one ./pWord2Vec_noBLAS $T noblas
done

echo ""
echo "================================================"
echo " TỔNG KẾT SO SÁNH                              "
echo "================================================"
printf "%-8s  %-20s  %-20s  %-10s\n" "Threads" "OpenBLAS (M w/s)" "noBLAS (M w/s)" "Ratio"
printf "%-8s  %-20s  %-20s  %-10s\n" "-------" "----------------" "--------------" "-----"

for T in 1 2 4 8 16; do
    OB=$(grep "^threads=$T " "$LOG_DIR/openblas_summary.log" | grep -oP 'throughput_M=\K[\d.]+')
    NB=$(grep "^threads=$T " "$LOG_DIR/noblas_summary.log"   | grep -oP 'throughput_M=\K[\d.]+')
    RATIO=$(awk "BEGIN {printf \"%.2f\", $OB / $NB}")
    printf "%-8s  %-20s  %-20s  %-10s\n" "$T" "$OB" "$NB" "${RATIO}x"
done

echo ""
echo "[DONE] Logs: $LOG_DIR"
