#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

GOOGLE_BIN="${PROJECT_ROOT}/baselines/google-word2vec/word2vec"
TRAIN_FILE="${PROJECT_ROOT}/data/text8"

RESULT_DIR="${PROJECT_ROOT}/results/google"
LOG_DIR="${PROJECT_ROOT}/results/logs/google"

THREADS="${1:-8}"

# Model configuration
VECTOR_SIZE=300
WINDOW_SIZE=5
NEGATIVE=5
SAMPLE="1e-4"
EPOCHS=5
MIN_COUNT=5
CBOW=0

if [[ ! -x "${GOOGLE_BIN}" ]]; then
    echo "Error: Google Word2Vec has not been built."
    echo "Run scripts/build_google_word2vec.sh first."
    exit 1
fi

if [[ ! -f "${TRAIN_FILE}" ]]; then
    echo "Error: Training file not found: ${TRAIN_FILE}"
    exit 1
fi

if ! [[ "${THREADS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: THREADS must be a positive integer."
    exit 1
fi

mkdir -p "${RESULT_DIR}" "${LOG_DIR}"

OUTPUT_FILE="${RESULT_DIR}/text8_t${THREADS}.txt"
LOG_FILE="${LOG_DIR}/text8_t${THREADS}.log"

echo "======================================"
echo " Google Word2Vec Baseline"
echo "======================================"
echo "Dataset:       text8"
echo "Threads:       ${THREADS}"
echo "Vector size:   ${VECTOR_SIZE}"
echo "Window:        ${WINDOW_SIZE}"
echo "Negative:      ${NEGATIVE}"
echo "Sample:        ${SAMPLE}"
echo "Epochs:        ${EPOCHS}"
echo "Min count:     ${MIN_COUNT}"
echo "CBOW:          ${CBOW}"
echo "======================================"

cd "${PROJECT_ROOT}"

{
    echo "START_TIME=$(date --iso-8601=seconds)"

    /usr/bin/time \
        -f "ELAPSED_SECONDS=%e" \
        "${GOOGLE_BIN}" \
        -train "${TRAIN_FILE}" \
        -output "${OUTPUT_FILE}" \
        -size "${VECTOR_SIZE}" \
        -window "${WINDOW_SIZE}" \
        -negative "${NEGATIVE}" \
        -sample "${SAMPLE}" \
        -threads "${THREADS}" \
        -binary 0 \
        -iter "${EPOCHS}" \
        -min-count "${MIN_COUNT}" \
        -cbow "${CBOW}"

    echo "END_TIME=$(date --iso-8601=seconds)"

} 2>&1 | tee "${LOG_FILE}"

echo
echo "Training completed."
echo "Embedding: ${OUTPUT_FILE}"
echo "Log:       ${LOG_FILE}"