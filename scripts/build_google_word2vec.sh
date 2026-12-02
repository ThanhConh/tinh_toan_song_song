#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GOOGLE_DIR="${PROJECT_ROOT}/baselines/google-word2vec"

if [[ ! -d "${GOOGLE_DIR}/.git" ]]; then
    mkdir -p "${PROJECT_ROOT}/baselines"

    git clone \
        https://github.com/tmikolov/word2vec.git \
        "${GOOGLE_DIR}"
fi

echo "======================================"
echo " Building Google Word2Vec"
echo "======================================"

cd "${GOOGLE_DIR}"

make clean
make -j"$(nproc)"

echo
echo "======================================"
echo " Build completed"
echo "======================================"

ls -lh word2vec

echo
echo "Compiler:"
gcc --version | head -n 1

echo
echo "Binary:"
file word2vec