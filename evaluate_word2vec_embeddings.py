#!/usr/bin/env python3
"""Evaluate Word2Vec text embeddings on WordSim-353 and Google analogy."""

import argparse
import csv
import gc
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "evaluation"
OUT = ROOT / "results" / "evaluation"
WORDSIM_URL = "https://www.gabrilovich.com/resources/data/wordsim353/wordsim353.zip"
ANALOGY_URL = "https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt"


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        print(f"[DATA] Found {path}")
        return
    print(f"[DATA] Downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())


def get_datasets():
    zip_path = DATA / "wordsim353.zip"
    analogy_path = DATA / "questions-words.txt"
    download(WORDSIM_URL, zip_path)
    download(ANALOGY_URL, analogy_path)

    wordsim_path = DATA / "combined.tab"
    if not wordsim_path.exists():
        with zipfile.ZipFile(zip_path) as archive:
            member = next(
                name for name in archive.namelist()
                if Path(name).name.lower() == "combined.tab"
            )
            wordsim_path.write_bytes(archive.read(member))
    return wordsim_path, analogy_path


def load_embedding(path: Path):
    print(f"\n[LOAD] {path}")
    words, vectors = [], []
    dimension = None
    declared_vocab = None

    with path.open(encoding="utf-8", errors="ignore") as stream:
        first = stream.readline().strip().split()
        if len(first) == 2 and all(x.isdigit() for x in first):
            declared_vocab, dimension = map(int, first)
        else:
            stream.seek(0)

        for line in stream:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue
            if dimension is None:
                dimension = len(vector)
            if len(vector) != dimension:
                continue
            words.append(parts[0].lower())
            vectors.append(vector)

    if not vectors:
        raise ValueError(f"No valid vectors found in {path}")

    matrix = np.vstack(vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix /= norms
    word_to_id = {word: i for i, word in enumerate(words)}
    print(f"[LOAD] {len(words):,} vectors, dimension={matrix.shape[1]}")
    if declared_vocab is not None and declared_vocab != len(words):
        print(f"[WARNING] Header={declared_vocab}, loaded={len(words)}")
    return word_to_id, matrix


def read_wordsim(path: Path):
    rows = []
    with path.open(encoding="utf-8", errors="ignore") as stream:
        for line in stream:
            fields = line.strip().split("\t")
            if len(fields) < 3:
                continue
            try:
                score = float(fields[2])
            except ValueError:
                continue
            rows.append((fields[0].lower(), fields[1].lower(), score))
    return rows


def evaluate_similarity(word_to_id, matrix, pairs, model_name):
    human, predicted = [], []
    for word1, word2, score in pairs:
        i, j = word_to_id.get(word1), word_to_id.get(word2)
        if i is None or j is None:
            continue
        human.append(score)
        predicted.append(float(matrix[i] @ matrix[j]))

    rho = float(spearmanr(human, predicted).statistic) if len(human) > 1 else float("nan")
    total, evaluated = len(pairs), len(human)
    coverage = evaluated / total if total else 0.0
    print(f"\n[{model_name}] WordSim-353")
    print(f"  Spearman rho: {rho:.4f}")
    print(f"  Evaluated: {evaluated}/{total}; coverage: {coverage:.2%}")
    return {
        "model": model_name, "dataset": "WordSim-353",
        "metric": "Spearman rho", "score": rho,
        "correct": "", "evaluated": evaluated, "total": total,
        "coverage": coverage, "category": "OVERALL",
    }


def read_analogies(path: Path):
    rows, category = [], "default"
    with path.open(encoding="utf-8", errors="ignore") as stream:
        for line in stream:
            fields = line.strip().lower().split()
            if not fields:
                continue
            if fields[0] == ":":
                category = "_".join(fields[1:])
            elif len(fields) == 4:
                rows.append((category, *fields))
    return rows


def evaluate_analogy(word_to_id, matrix, questions, model_name, batch_size):
    groups = defaultdict(lambda: {"correct": 0, "evaluated": 0, "total": 0})
    valid = []
    for category, a, b, c, answer in questions:
        groups[category]["total"] += 1
        ids = [word_to_id.get(w) for w in (a, b, c, answer)]
        if any(i is None for i in ids):
            continue
        valid.append((category, *ids))

    print(f"\n[{model_name}] Google Word Analogy")
    print(f"  Answerable: {len(valid):,}/{len(questions):,}")

    for start in range(0, len(valid), batch_size):
        batch = valid[start:start + batch_size]
        categories = [x[0] for x in batch]
        a = np.asarray([x[1] for x in batch], dtype=np.int32)
        b = np.asarray([x[2] for x in batch], dtype=np.int32)
        c = np.asarray([x[3] for x in batch], dtype=np.int32)
        expected = np.asarray([x[4] for x in batch], dtype=np.int32)

        # 3CosAdd: argmax_w cosine(v_b - v_a + v_c, v_w).
        query = matrix[b] - matrix[a] + matrix[c]
        scores = query @ matrix.T
        row_ids = np.arange(len(batch))
        scores[row_ids, a] = -np.inf
        scores[row_ids, b] = -np.inf
        scores[row_ids, c] = -np.inf
        predictions = np.argmax(scores, axis=1)

        for category, is_correct in zip(categories, predictions == expected):
            groups[category]["evaluated"] += 1
            groups[category]["correct"] += int(is_correct)

        if (start // batch_size + 1) % 20 == 0:
            print(f"  Processed {min(start + batch_size, len(valid)):,}/{len(valid):,}")
        del scores, query

    total_correct = sum(v["correct"] for v in groups.values())
    total_evaluated = sum(v["evaluated"] for v in groups.values())
    total_questions = len(questions)
    category_rows = []

    print(f"  {'Category':35s} {'Accuracy':>10s} {'Coverage':>10s}")
    for category in sorted(groups):
        v = groups[category]
        accuracy = v["correct"] / v["evaluated"] if v["evaluated"] else float("nan")
        coverage = v["evaluated"] / v["total"] if v["total"] else 0.0
        print(f"  {category:35s} {accuracy:9.2%} {coverage:9.2%}")
        category_rows.append({
            "model": model_name, "dataset": "Google Analogy",
            "metric": "Accuracy", "score": accuracy,
            "correct": v["correct"], "evaluated": v["evaluated"],
            "total": v["total"], "coverage": coverage,
            "category": category,
        })

    accuracy = total_correct / total_evaluated if total_evaluated else float("nan")
    coverage = total_evaluated / total_questions if total_questions else 0.0
    print(f"  Overall accuracy: {accuracy:.2%}")
    print(f"  Overall coverage: {coverage:.2%}")
    print(f"  Correct: {total_correct:,}/{total_evaluated:,}")

    overall = {
        "model": model_name, "dataset": "Google Analogy",
        "metric": "Accuracy", "score": accuracy,
        "correct": total_correct, "evaluated": total_evaluated,
        "total": total_questions, "coverage": coverage,
        "category": "OVERALL",
    }
    return overall, category_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--google", type=Path,
        default=ROOT / "results/embeddings/text8_t8.txt",
    )
    parser.add_argument(
        "--hogbatch", type=Path,
        default=ROOT / "results/embeddings/text8_hogbatch_t8.txt",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-analogy", action="store_true")
    args = parser.parse_args()

    for path in (args.google, args.hogbatch):
        if not path.exists():
            raise FileNotFoundError(path)

    wordsim_path, analogy_path = get_datasets()
    pairs = read_wordsim(wordsim_path)
    questions = [] if args.skip_analogy else read_analogies(analogy_path)
    OUT.mkdir(parents=True, exist_ok=True)

    summary, categories = [], []
    models = [
        ("Google Word2Vec", args.google),
        ("pWord2Vec HogBatch", args.hogbatch),
    ]

    for name, path in models:
        word_to_id, matrix = load_embedding(path)
        summary.append(evaluate_similarity(word_to_id, matrix, pairs, name))
        if not args.skip_analogy:
            overall, per_category = evaluate_analogy(
                word_to_id, matrix, questions, name, args.batch_size
            )
            summary.append(overall)
            categories.extend(per_category)
        del word_to_id, matrix
        gc.collect()

    summary_path = OUT / "summary.csv"
    fields = [
        "model", "dataset", "metric", "score", "correct",
        "evaluated", "total", "coverage", "category",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    if categories:
        category_path = OUT / "analogy_by_category.csv"
        with category_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(categories)
        print(f"[RESULT] Per-category results: {category_path}")

    print(f"\n[DONE] Summary: {summary_path}")


if __name__ == "__main__":
    main()
