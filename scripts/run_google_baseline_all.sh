
    
  
#!/usr/bin/env bash
set -Eeuo pipefail

# Run the original Google Word2Vec implementation with the same
# Skip-gram hyperparameters used by pWord2Vec.
#
# Run from any directory:
#   bash scripts/run_google_baseline_all.sh
#
# Optional overrides:
#   GOOGLE_BIN=baselines/google-word2vec/word2vec
#   TRAIN_FILE=data/text8
#   EPOCHS=5 SIZE=300 WINDOW=5 NEGATIVE=5 SAMPLE=1e-4 MIN_COUNT=5
#   bash scripts/run_google_baseline_all.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

GOOGLE_DIR="${GOOGLE_DIR:-baselines/google-word2vec}"
GOOGLE_BIN="${GOOGLE_BIN:-${GOOGLE_DIR}/word2vec}"

TRAIN_FILE="${TRAIN_FILE:-data/text8}"
EPOCHS="${EPOCHS:-5}"
SIZE="${SIZE:-300}"
WINDOW="${WINDOW:-5}"
NEGATIVE="${NEGATIVE:-5}"
SAMPLE="${SAMPLE:-1e-4}"
MIN_COUNT="${MIN_COUNT:-5}"
BINARY="${BINARY:-0}"
CBOW="${CBOW:-0}"       # 0 = Skip-gram, 1 = CBOW
THREADS_LIST="${THREADS_LIST:-1 2 4 18 36 72}"

EMBED_DIR="${EMBED_DIR:-results/embeddings/google}"
LOG_DIR="${LOG_DIR:-results/throughput/google}"
mkdir -p "$EMBED_DIR" "$LOG_DIR"

if [[ ! -f "$TRAIN_FILE" ]]; then
    echo "[ERROR] Training corpus not found: $TRAIN_FILE" >&2
    exit 1
fi

if [[ ! -x "$GOOGLE_BIN" ]]; then
    echo "[ERROR] Google Word2Vec executable not found or not executable:"
    echo "        $GOOGLE_BIN"
    echo
    echo "Build it first (from the project root), for example:"
    echo "  make -C \"$GOOGLE_DIR\""
    echo
    echo "If the binary has another name or location, set GOOGLE_BIN:"
    echo "  GOOGLE_BIN=/path/to/word2vec bash scripts/run_google_baseline_all.sh"
    exit 1
fi

echo "============================================================"
echo "Google Word2Vec benchmark"
echo "Architecture : $([[ "$CBOW" == "0" ]] && echo "Skip-gram" || echo "CBOW")"
echo "Corpus       : $TRAIN_FILE"
echo "Threads      : $THREADS_LIST"
echo "Epochs       : $EPOCHS"
echo "Dimension    : $SIZE"
echo "Window       : $WINDOW"
echo "Negative     : $NEGATIVE"
echo "Sample       : $SAMPLE"
echo "Min count    : $MIN_COUNT"
echo "Binary       : $BINARY"
echo "============================================================"

for threads in $THREADS_LIST; do
    output_file="${EMBED_DIR}/text8_t${threads}.txt"
    log_file="${LOG_DIR}/t${threads}.log"

    echo
    echo "[$(date '+%F %T')] Starting Google Word2Vec: ${threads} threads"
    echo "Embedding: $output_file"
    echo "Log      : $log_file"

    # /usr/bin/time writes the performance summary to stderr.
    # The program's stdout and stderr, plus the time summary, are
    # collected in one log file.
    /usr/bin/time \
        -f "\n===== PERFORMANCE =====\nElapsed time: %e seconds\nCPU time: %U seconds\nSystem time: %S seconds\nCPU utilization: %P\nMax memory: %M KB\n" \
        "$GOOGLE_BIN" \
        -train "$TRAIN_FILE" \
        -output "$output_file" \
        -size "$SIZE" \
        -window "$WINDOW" \
        -negative "$NEGATIVE" \
        -sample "$SAMPLE" \
        -threads "$threads" \
        -binary "$BINARY" \
        -iter "$EPOCHS" \
        -min-count "$MIN_COUNT" \
        -cbow "$CBOW" \
        > "$log_file" 2>&1

    echo "[$(date '+%F %T')] Finished: ${threads} threads"
    grep -E "Vocab size:|Words in train file:|Progress:|Elapsed time:|CPU time:|System time:|CPU utilization:|Max memory:" \
        "$log_file" || true
done

echo
echo "All Google Word2Vec runs completed."
echo "Embeddings: $EMBED_DIR"
echo "Logs      : $LOG_DIR"

