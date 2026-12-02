#!/bin/bash
# ============================================================
# Script chạy thực nghiệm pWord2Vec trên text8
# Máy: AMD Ryzen 7 8845H, 16 logical cores
# Mục tiêu: đo throughput ở các mức thread khác nhau
# ============================================================

set -e

BINARY=./pWord2Vec
DATA=./data/text8
EMBED_DIR=./results/embeddings
THRU_DIR=./results/throughput
LOG_DIR=./results/logs

mkdir -p "$EMBED_DIR" "$THRU_DIR" "$LOG_DIR"

# Tham số cố định (giống bài báo, dùng text8)
SIZE=300
WINDOW=5
NEGATIVE=5
SAMPLE=1e-4
ITER=5
MIN_COUNT=5
BATCH_SIZE=11
BINARY_FLAG=0

# Danh sách số thread cần chạy
# Điều chỉnh theo số core máy bạn (tối đa 16 trên Ryzen 7 8845H)
THREAD_LIST=(1 2 4 8 16)

echo "=============================="
echo " pWord2Vec Benchmark - text8  "
echo "=============================="
echo "Dataset : $DATA"
echo "Embedding dim: $SIZE | Window: $WINDOW | Negative: $NEGATIVE"
echo "Sample: $SAMPLE | Iter: $ITER | Batch: $BATCH_SIZE"
echo ""

# Lần chạy đầu: lưu vocab để tái sử dụng (tiết kiệm thời gian)
VOCAB_FILE="$EMBED_DIR/text8_vocab.txt"
if [ ! -f "$VOCAB_FILE" ]; then
    echo "[VOCAB] Đang xây dựng vocabulary..."
    $BINARY -train $DATA -save-vocab "$VOCAB_FILE" \
            -output /dev/null \
            -size $SIZE -window $WINDOW -negative $NEGATIVE \
            -sample $SAMPLE -threads 1 -binary $BINARY_FLAG \
            -iter 1 -min-count $MIN_COUNT -batch-size $BATCH_SIZE 2>&1 | tail -3
    echo "[VOCAB] Đã lưu vocab vào $VOCAB_FILE"
fi

# Vòng lặp chạy từng cấu hình thread
for T in "${THREAD_LIST[@]}"; do
    OUTPUT="$EMBED_DIR/text8_t${T}.txt"
    LOG="$LOG_DIR/text8_t${T}.log"
    THRU_LOG="$THRU_DIR/t${T}.log"

    echo "-------------------------------"
    echo "[RUN] Threads = $T"
    echo "      Output  : $OUTPUT"
    echo "      Log     : $LOG"
    echo ""

    # /usr/bin/time ghi thời gian thực (elapsed) vào stderr
    /usr/bin/time -f "ELAPSED=%e MAXRSS=%M" \
        $BINARY \
            -train $DATA \
            -read-vocab "$VOCAB_FILE" \
            -output "$OUTPUT" \
            -size $SIZE -window $WINDOW -negative $NEGATIVE \
            -sample $SAMPLE -threads $T -binary $BINARY_FLAG \
            -iter $ITER -min-count $MIN_COUNT -batch-size $BATCH_SIZE \
        > >(tee "$LOG") 2>&1

    # Trích xuất thời gian từ log
    ELAPSED=$(grep "ELAPSED=" "$LOG" | tail -1 | sed 's/.*ELAPSED=\([^ ]*\).*/\1/')
    MAXRSS_KB=$(grep "MAXRSS=" "$LOG" | tail -1 | sed 's/.*MAXRSS=\([^ ]*\).*/\1/')
    MAXRSS_MB=$(echo "scale=2; $MAXRSS_KB / 1024" | bc)

    # Throughput = (corpus_words * iter) / elapsed_seconds
    CORPUS_WORDS=16718843
    TOTAL_WORDS=$((CORPUS_WORDS * ITER))
    THROUGHPUT=$(echo "scale=0; $TOTAL_WORDS / $ELAPSED" | bc)
    THROUGHPUT_M=$(echo "scale=4; $THROUGHPUT / 1000000" | bc)

    # Lưu kết quả throughput
    echo "threads=$T elapsed=${ELAPSED}s throughput=${THROUGHPUT} words/s (${THROUGHPUT_M} M words/s) maxrss=${MAXRSS_MB}MB" | tee "$THRU_LOG"
    echo ""
done

echo "=============================="
echo " Tổng kết throughput          "
echo "=============================="
printf "%-10s %-16s %-20s %-16s\n" "Threads" "Time (s)" "Throughput (w/s)" "Throughput (Mw/s)"
printf "%-10s %-16s %-20s %-16s\n" "-------" "--------" "----------------" "-----------------"

for T in "${THREAD_LIST[@]}"; do
    THRU_LOG="$THRU_DIR/t${T}.log"
    if [ -f "$THRU_LOG" ]; then
        ELAPSED=$(grep -oP 'elapsed=\K[^\s]+' "$THRU_LOG" | sed 's/s//')
        THROUGHPUT=$(grep -oP 'throughput=\K[^\s]+' "$THRU_LOG" | cut -d' ' -f1)
        THROUGHPUT_M=$(grep -oP '\(\K[^)]+' "$THRU_LOG" | sed 's/ M words\/s//')
        printf "%-10s %-16s %-20s %-16s\n" "$T" "$ELAPSED" "$THROUGHPUT" "$THROUGHPUT_M"
    fi
done

echo ""
echo "[DONE] Kết quả embedding lưu ở: $EMBED_DIR"
echo "[DONE] Kết quả log lưu ở: $LOG_DIR"
echo ""
echo "Bước tiếp theo: chạy đánh giá embedding quality:"
echo "  python3 evaluate_word2vec_embeddings.py --hogbatch results/embeddings/text8_t8.txt --google results/embeddings/google/text8_t8.txt"
