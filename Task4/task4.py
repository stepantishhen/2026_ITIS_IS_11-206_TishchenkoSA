#!/usr/bin/env python3
"""
Задание №4: прямоугольные матрицы TF и TF-IDF по коллекции лемм (Task2/processed_pages).

Сохраняются только CSV-матрицы: строки = термины, столбцы = doc_id.
Внутренние функции load_corpus / compute_* используются также в Task5.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import Counter, defaultdict

DECIMALS = 6


def round_val(x: float) -> float:
    return round(x, DECIMALS)


def load_corpus(input_dir: str) -> tuple[dict[int, list[str]], int]:
    """doc_id -> список токенов (лемм) по порядку; N = число документов."""
    docs_tokens: dict[int, list[str]] = {}
    for name in sorted(os.listdir(input_dir), key=lambda x: (len(x), x)):
        if not name.endswith(".txt"):
            continue
        stem = os.path.splitext(name)[0]
        if not stem.isdigit():
            continue
        doc_id = int(stem)
        path = os.path.join(input_dir, name)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        tokens = [t for t in text.split() if t]
        docs_tokens[doc_id] = tokens
    if not docs_tokens:
        raise ValueError(f"Нет документов в {input_dir!r}")
    n_docs = len(docs_tokens)
    return docs_tokens, n_docs


def compute_tf(docs_tokens: dict[int, list[str]]) -> dict[tuple[int, str], float]:
    """TF для каждой пары (doc_id, term), term встречается в документе."""
    tf: dict[tuple[int, str], float] = {}
    for doc_id, tokens in docs_tokens.items():
        if not tokens:
            continue
        total = len(tokens)
        counts = Counter(tokens)
        for term, cnt in counts.items():
            tf[(doc_id, term)] = cnt / total
    return tf


def compute_df(tf_keys: set[tuple[int, str]]) -> dict[str, int]:
    df: dict[str, int] = defaultdict(int)
    for doc_id, term in tf_keys:
        df[term] += 1
    return dict(df)


def compute_idf(n_docs: int, df: dict[str, int]) -> dict[str, float]:
    """IDF = log10(N / df), для терминов с df >= 1."""
    idf: dict[str, float] = {}
    for term, dfi in df.items():
        if dfi <= 0:
            continue
        idf[term] = math.log10(n_docs / dfi)
    return idf


def compute_tfidf(
    tf: dict[tuple[int, str], float],
    idf: dict[str, float],
) -> dict[tuple[int, str], float]:
    out: dict[tuple[int, str], float] = {}
    for (doc_id, term), tfv in tf.items():
        if term not in idf:
            continue
        out[(doc_id, term)] = tfv * idf[term]
    return out


def pick_doc_ids_for_matrix(all_doc_ids: list[int], max_docs: int) -> list[int]:
    return sorted(all_doc_ids)[:max_docs]


def pick_terms_for_matrix(
    tf: dict[tuple[int, str], float],
    doc_ids: set[int],
    max_terms: int,
) -> list[str]:
    """Термины с наибольшей суммой TF по выбранным документам (плотнее матрица)."""
    agg: dict[str, float] = defaultdict(float)
    for (d, t), v in tf.items():
        if d in doc_ids:
            agg[t] += v
    ordered = sorted(agg.keys(), key=lambda x: (-agg[x], x))
    return ordered[:max_terms]


def write_matrix_csv(
    path: str,
    values: dict[tuple[int, str], float],
    doc_ids: list[int],
    terms: list[str],
    empty: str = "0",
) -> None:
    """
    Прямоугольная таблица CSV: первая колонка — term, далее по одному столбцу на документ.
    Нет пары (doc, term) — 0 или empty.
    """
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["term"] + [str(d) for d in doc_ids])
        for term in terms:
            row = [term]
            for d in doc_ids:
                v = values.get((d, term), 0.0)
                if v == 0.0 and (d, term) not in values:
                    row.append(empty)
                else:
                    row.append(f"{round_val(v):.{DECIMALS}f}")
            w.writerow(row)


def main() -> None:
    p = argparse.ArgumentParser(description="Матрицы TF и TF-IDF (CSV) по коллекции лемм")
    p.add_argument("--input", default="Task2/processed_pages", help="Папка с N.txt (леммы)")
    p.add_argument(
        "--output-dir",
        default="Task4/tables",
        help="Каталог для tf_matrix.csv и tfidf_matrix.csv",
    )
    p.add_argument(
        "--matrix-docs",
        type=int,
        default=15,
        help="Сколько первых по номеру документов в матрицах (0 = не строить)",
    )
    p.add_argument(
        "--matrix-terms",
        type=int,
        default=20,
        help="Сколько терминов (с наибольшей суммой TF в выбранных документах)",
    )
    args = p.parse_args()

    if args.matrix_docs <= 0 or args.matrix_terms <= 0:
        print("Укажите --matrix-docs и --matrix-terms больше 0.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    try:
        docs_tokens, n_docs = load_corpus(args.input)
    except ValueError as e:
        print(e, file=sys.stderr)
        sys.exit(1)

    tf = compute_tf(docs_tokens)
    df = compute_df(set(tf.keys()))
    idf = compute_idf(n_docs, df)
    tfidf = compute_tfidf(tf, idf)

    all_ids = sorted({d for d, _ in tf.keys()})
    m_docs = pick_doc_ids_for_matrix(all_ids, args.matrix_docs)
    dset = set(m_docs)
    m_terms = pick_terms_for_matrix(tf, dset, args.matrix_terms)

    tf_mat_path = os.path.join(args.output_dir, "tf_matrix.csv")
    tfidf_mat_path = os.path.join(args.output_dir, "tfidf_matrix.csv")
    write_matrix_csv(tf_mat_path, tf, m_docs, m_terms)
    write_matrix_csv(tfidf_mat_path, tfidf, m_docs, m_terms)

    print(f"Документов в коллекции: {n_docs}")
    print(f"Матрица: документов × терминов = {len(m_docs)} × {len(m_terms)}")
    print("Сохранено:")
    print(f"  {tf_mat_path}")
    print(f"  {tfidf_mat_path}")


if __name__ == "__main__":
    main()
