#!/bin/bash
# So sánh 3 BLAS backends: AOCL-BLIS vs OpenBLAS vs noBLAS
# Chạy 3 lần mỗi cấu hình, lấy median
# noBLAS T=1 bỏ qua (đã có dữ liệu cũ: 778.79s)

set -e
cd "$(dirname "$0")"

CORPUS=16718843; ITER=5; TOTAL=$((CORPUS * ITER))
LOG_DIR=./results/throughput/blas_compare
mkdir -p "$LOG_DIR"

RUNS=3
export BLIS_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

run_median() {
    local BINARY=$1; local T=$2
    local TIMES=()
    for RUN in $(seq 1 $RUNS); do
        local E
        E=$( { /usr/bin/time -f "%e" \
            $BINARY -train data/text8 -output /dev/null \
                -size 300 -window 5 -negative 5 -sample 1e-4 \
                -threads $T -binary 0 -iter $ITER -min-count 5 -batch-size 11 \
            > /dev/null ; } 2>&1 | tail -1 )
        TIMES+=($E)
        printf "run%d=%.2fs " $RUN $E
    done
    echo ""
    printf '%s\n' "${TIMES[@]}" | sort -n | awk 'NR==2{print}'
}

declare -A RB   # BLIS elapsed
declare -A RO   # OpenBLAS elapsed
declare -A RN   # noBLAS elapsed

echo "════════════════════════════════════════════════════"
echo " AOCL-BLIS (AMD Zen3-optimized)"
echo "════════════════════════════════════════════════════"
for T in 1 2 4 8 16; do
    printf "  T=%2d  " $T
    E=$(run_median ./pWord2Vec $T)
    RB[$T]=$E
    printf "  median=%.2fs  → %s w/s\n" $E $(awk "BEGIN{printf \"%.0f\",$TOTAL/$E}")
done

echo ""
echo "════════════════════════════════════════════════════"
echo " OpenBLAS (system)"
echo "════════════════════════════════════════════════════"
for T in 1 2 4 8 16; do
    printf "  T=%2d  " $T
    E=$(run_median ./pWord2Vec_openblas $T)
    RO[$T]=$E
    printf "  median=%.2fs  → %s w/s\n" $E $(awk "BEGIN{printf \"%.0f\",$TOTAL/$E}")
done

echo ""
echo "════════════════════════════════════════════════════"
echo " noBLAS (plain SIMD, T>=2 only; T=1 dùng dữ liệu cũ)"
echo "════════════════════════════════════════════════════"
RN[1]=778.79  # từ dữ liệu cũ
printf "  T= 1  (dữ liệu cũ)  median=778.79s  → %s w/s\n" \
    $(awk "BEGIN{printf \"%.0f\",$TOTAL/778.79}")
for T in 2 4 8 16; do
    printf "  T=%2d  " $T
    E=$(run_median ./pWord2Vec_noBLAS $T)
    RN[$T]=$E
    printf "  median=%.2fs  → %s w/s\n" $E $(awk "BEGIN{printf \"%.0f\",$TOTAL/$E}")
done

# ── Lưu summary ──────────────────────────────────────────
> "$LOG_DIR/summary.log"
for T in 1 2 4 8 16; do
    MB=$(awk "BEGIN{printf \"%.4f\",$TOTAL/${RB[$T]}/1e6}")
    MO=$(awk "BEGIN{printf \"%.4f\",$TOTAL/${RO[$T]}/1e6}")
    MN=$(awk "BEGIN{printf \"%.4f\",$TOTAL/${RN[$T]}/1e6}")
    echo "T=$T blis=${RB[$T]} blis_M=$MB openblas=${RO[$T]} openblas_M=$MO noblas=${RN[$T]} noblas_M=$MN" \
        >> "$LOG_DIR/summary.log"
done

# ── Bảng tổng kết ────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════════════════════"
echo " TỔNG KẾT — throughput (M w/s), speedup nội bộ, so sánh BLIS vs others"
echo "════════════════════════════════════════════════════════════════════════"
printf "%-4s  %-12s  %-12s  %-12s  %-10s  %-10s\n" \
    "T" "BLIS(Mw/s)" "OBlas(Mw/s)" "noBLAS(Mw/s)" "BLIS/noBL" "BLIS/OBlas"
printf "%-4s  %-12s  %-12s  %-12s  %-10s  %-10s\n" \
    "----" "----------" "-----------" "------------" "---------" "----------"

T1_B=${RB[1]}
for T in 1 2 4 8 16; do
    MB=$(awk "BEGIN{printf \"%.4f\",$TOTAL/${RB[$T]}/1e6}")
    MO=$(awk "BEGIN{printf \"%.4f\",$TOTAL/${RO[$T]}/1e6}")
    MN=$(awk "BEGIN{printf \"%.4f\",$TOTAL/${RN[$T]}/1e6}")
    SP=$(awk "BEGIN{printf \"%.2f\",$T1_B/${RB[$T]}}")
    RBN=$(awk "BEGIN{printf \"%.2f\",${RN[$T]}/${RB[$T]}}")   # BLIS vs noBLAS
    RBO=$(awk "BEGIN{printf \"%.2f\",${RO[$T]}/${RB[$T]}}")   # BLIS vs OpenBLAS
    printf "%-4s  %-12s  %-12s  %-12s  %-10s  %-10s\n" \
        "$T" "${MB}(${SP}x)" "$MO" "$MN" "${RBN}x" "${RBO}x"
done

echo ""
echo "[DONE] Log: $LOG_DIR/summary.log"
