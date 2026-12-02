#!/bin/bash
# ============================================================
# Sensitivity analysis: batch_size và negative_samples
# Binary: pWord2Vec_noBLAS (không dùng BLAS, plain SIMD)
# Cố định: threads=8, dim=300, window=5, sample=1e-4,
#          iter=3 (giảm từ 5 xuống 3 để chạy nhanh hơn),
#          min-count=5
# ============================================================
set -e
cd "$(dirname "$0")"

BINARY=./pWord2Vec_noBLAS
DATA=./data/text8
LOG_DIR=./results/sensitivity
mkdir -p "$LOG_DIR"

CORPUS=16718843
ITER=3
TOTAL=$((CORPUS * ITER))
THREADS=8
DIM=300
WINDOW=5
SAMPLE=1e-4
MIN_COUNT=5

# Giá trị mặc định khi thay đổi tham số kia
DEFAULT_BATCH=11
DEFAULT_NEG=5

run_one() {
    local BATCH=$1 NEG=$2 TAG=$3
    local LOG="$LOG_DIR/${TAG}.log"
    /usr/bin/time -f "ELAPSED=%e" \
        $BINARY \
            -train $DATA -output /dev/null \
            -size $DIM -window $WINDOW \
            -negative $NEG -sample $SAMPLE \
            -threads $THREADS -binary 0 \
            -iter $ITER -min-count $MIN_COUNT \
            -batch-size $BATCH \
        > "$LOG" 2>&1
    grep -oP 'ELAPSED=\K[\d.]+' "$LOG"
}

# ── Thí nghiệm 1: thay đổi batch_size (1→11), negative cố định = 5 ─────
echo "════════════════════════════════════════════════"
echo " Thí nghiệm 1: batch_size 1→11  (negative=$DEFAULT_NEG)"
echo "════════════════════════════════════════════════"
> "$LOG_DIR/batch_size_results.csv"
echo "batch_size,elapsed_s,throughput_wps,throughput_M" >> "$LOG_DIR/batch_size_results.csv"

for BATCH in $(seq 1 11); do
    printf "  batch_size=%2d  ... " $BATCH
    E=$(run_one $BATCH $DEFAULT_NEG "batch${BATCH}_neg${DEFAULT_NEG}")
    THRU=$(awk "BEGIN{printf \"%.0f\",$TOTAL/$E}")
    THRU_M=$(awk "BEGIN{printf \"%.4f\",$TOTAL/$E/1e6}")
    printf "elapsed=%.2fs  → %s w/s  (%s M w/s)\n" $E $THRU $THRU_M
    echo "$BATCH,$E,$THRU,$THRU_M" >> "$LOG_DIR/batch_size_results.csv"
done

# ── Thí nghiệm 2: thay đổi negative (1→11), batch_size cố định = 11 ────
echo ""
echo "════════════════════════════════════════════════"
echo " Thí nghiệm 2: negative 1→11  (batch_size=$DEFAULT_BATCH)"
echo "════════════════════════════════════════════════"
> "$LOG_DIR/negative_results.csv"
echo "negative,elapsed_s,throughput_wps,throughput_M" >> "$LOG_DIR/negative_results.csv"

for NEG in $(seq 1 11); do
    printf "  negative=%2d  ... " $NEG
    E=$(run_one $DEFAULT_BATCH $NEG "batch${DEFAULT_BATCH}_neg${NEG}")
    THRU=$(awk "BEGIN{printf \"%.0f\",$TOTAL/$E}")
    THRU_M=$(awk "BEGIN{printf \"%.4f\",$TOTAL/$E/1e6}")
    printf "elapsed=%.2fs  → %s w/s  (%s M w/s)\n" $E $THRU $THRU_M
    echo "$NEG,$E,$THRU,$THRU_M" >> "$LOG_DIR/negative_results.csv"
done

echo ""
echo "════════════════════════════════════════════════"
echo " KẾT QUẢ"
echo "════════════════════════════════════════════════"
echo ""
echo "--- batch_size (negative=$DEFAULT_NEG) ---"
column -t -s, "$LOG_DIR/batch_size_results.csv"
echo ""
echo "--- negative (batch_size=$DEFAULT_BATCH) ---"
column -t -s, "$LOG_DIR/negative_results.csv"
echo ""
echo "[DONE] CSV: $LOG_DIR/"
