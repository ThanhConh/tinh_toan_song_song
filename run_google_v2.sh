#!/bin/bash
# ============================================================
# run_google_v2.sh
# Chạy lại Google word2vec cho threads 1,2,4,8,16
# Mỗi cấu hình chạy 3 lần, lấy median để loại nhiễu
# ============================================================

set -e

BINARY=./baselines/google-word2vec/word2vec
DATA=./data/text8
LOG_DIR=./results/throughput/google_v2
EMBED_DIR=./results/embeddings/google_v2

mkdir -p "$LOG_DIR" "$EMBED_DIR"

# Tham số — giống hệt run cũ để so sánh được
SIZE=300
WINDOW=5
NEGATIVE=5
SAMPLE=1e-4
ITER=5
MIN_COUNT=5
RUNS=3          # số lần lặp mỗi cấu hình
CORPUS_WORDS=16718843

THREAD_LIST=(1 2 4 8 16)

echo "=============================================="
echo " Google word2vec v2 Benchmark — text8        "
echo " Threads: ${THREAD_LIST[*]}, Runs/config: $RUNS"
echo "=============================================="
echo ""

# Làm ấm CPU cache: chạy 1 epoch nhẹ trước
echo "[WARMUP] Chạy 1 epoch nhẹ để ổn định cache..."
$BINARY -train $DATA -output /tmp/warmup.txt \
  -size 100 -window 5 -negative 5 -sample 1e-4 \
  -threads 4 -binary 0 -iter 1 -min-count 5 -cbow 0 \
  > /dev/null 2>&1
echo "[WARMUP] Xong."
echo ""

for T in "${THREAD_LIST[@]}"; do
    echo "----------------------------------------------"
    echo "[CONFIG] Threads = $T"
    
    ELAPSED_LIST=()

    for RUN in $(seq 1 $RUNS); do
        OUTPUT="$EMBED_DIR/text8_t${T}_run${RUN}.txt"
        LOG="$LOG_DIR/t${T}_run${RUN}.log"

        echo -n "  [Run $RUN/$RUNS] "

        /usr/bin/time -f "===== PERFORMANCE =====
Elapsed time: %e seconds
CPU time: %U seconds
System time: %S seconds
CPU utilization: %P
Max memory: %M KB" \
            $BINARY \
                -train $DATA \
                -output "$OUTPUT" \
                -size $SIZE -window $WINDOW -negative $NEGATIVE \
                -sample $SAMPLE -threads $T -binary 0 \
                -iter $ITER -min-count $MIN_COUNT -cbow 0 \
            > "$LOG" 2>&1

        ELAPSED=$(grep "Elapsed time:" "$LOG" | grep -oP '[\d.]+' | head -1)
        ELAPSED_LIST+=("$ELAPSED")
        THRU=$(echo "scale=0; $CORPUS_WORDS * $ITER / $ELAPSED" | bc)
        echo "elapsed=${ELAPSED}s  throughput=${THRU} w/s"
    done

    # Tính median từ 3 lần chạy
    MEDIAN=$(printf '%s\n' "${ELAPSED_LIST[@]}" | \
        python3 -c "import sys; vals=sorted(float(l) for l in sys.stdin); print(vals[len(vals)//2])")
    THRU_MEDIAN=$(echo "scale=0; $CORPUS_WORDS * $ITER / $MEDIAN" | bc)
    THRU_M=$(echo "scale=4; $THRU_MEDIAN / 1000000" | bc)

    echo "  [MEDIAN] elapsed=${MEDIAN}s  throughput=${THRU_MEDIAN} w/s  (${THRU_M} M w/s)"
    echo "threads=$T elapsed_median=${MEDIAN} throughput=${THRU_MEDIAN} throughput_M=${THRU_M}" \
        > "$LOG_DIR/t${T}_summary.log"
    echo ""
done

# ============================================================
# Tổng kết
# ============================================================
echo "=============================================="
echo " KẾT QUẢ GOOGLE WORD2VEC v2                  "
echo "=============================================="
printf "%-10s %-16s %-20s %-16s %-12s\n" \
    "Threads" "Elapsed (s)" "Throughput (w/s)" "Thru (M w/s)" "Speedup"

T1_ELAPSED=""
for T in "${THREAD_LIST[@]}"; do
    SUMMARY="$LOG_DIR/t${T}_summary.log"
    if [ ! -f "$SUMMARY" ]; then continue; fi

    ELAPSED=$(grep -oP 'elapsed_median=\K[\d.]+' "$SUMMARY")
    THRU=$(grep -oP 'throughput=\K\d+' "$SUMMARY" | head -1)
    THRU_M=$(grep -oP 'throughput_M=\K[\d.]+' "$SUMMARY")

    if [ -z "$T1_ELAPSED" ]; then
        T1_ELAPSED=$ELAPSED
        SPEEDUP="1.00x"
    else
        SPEEDUP=$(echo "scale=2; $T1_ELAPSED / $ELAPSED" | bc)"x"
    fi

    printf "%-10s %-16s %-20s %-16s %-12s\n" \
        "$T" "$ELAPSED" "$THRU" "$THRU_M" "$SPEEDUP"
done

echo ""
echo "[DONE] Logs: $LOG_DIR"
echo "[DONE] Embeddings: $EMBED_DIR"
