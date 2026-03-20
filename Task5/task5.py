#!/usr/bin/env python3
"""
Задание №5: векторный поиск по TF-IDF индексу (задание №4).

Используются таблицы Task4: tf.tsv (tf в документе) и idf.tsv (df по коллекции).
Вес термина в документе: w(t,d) = TF(t,d) * IDF_smooth(t),
где IDF_smooth(t) = log10(1 + N/(df(t)+1)) — положительный вес для любого df,
в том числе когда термин встречается во всех документах (df=N).

Запрос: вес w_q(t) = (0.5 + 0.5 * tf_q(t)/max_tf_q) * IDF_smooth(t).
Релевантность: косинусная близость cos(q, d) = (q·d) / (||q|| * ||d||).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict

DECIMALS = 6


def round_val(x: float) -> float:
    return round(x, DECIMALS)


def load_df(path: str) -> dict[str, int]:
    """term -> df (число документов с термином)."""
    df: dict[str, int] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        next(r, None)
        for row in r:
            if len(row) < 2:
                continue
            term, dfs = row[0], row[1]
            try:
                df[term] = int(dfs)
            except ValueError:
                continue
    return df


def count_docs_from_tf(path: str) -> int:
    """Число документов N по уникальным doc_id в tf.tsv."""
    ids: set[int] = set()
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        next(r, None)
        for row in r:
            if len(row) < 3:
                continue
            try:
                ids.add(int(row[0]))
            except ValueError:
                continue
    return len(ids)


def idf_smooth(df_t: int, n_docs: int) -> float:
    """IDF > 0 для любого df (в т.ч. df = N)."""
    return math.log10(1.0 + n_docs / (df_t + 1))


def load_vector_index(
    tf_path: str,
    df_map: dict[str, int],
    n_docs: int,
) -> tuple[dict[int, float], dict[str, list[tuple[int, float]]]]:
    """
    Веса документов: tf(t,d) * idf_smooth(df(t)).
    Возвращает doc_norm[doc_id] и postings[term] = [(doc_id, weight), ...].
    """
    doc_square_sum: dict[int, float] = defaultdict(float)
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)

    with open(tf_path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        next(r, None)
        for row in r:
            if len(row) < 3:
                continue
            try:
                doc_id = int(row[0])
                term = row[1]
                tf_val = float(row[2])
            except (ValueError, IndexError):
                continue
            if term not in df_map:
                continue
            idf_v = idf_smooth(df_map[term], n_docs)
            w = tf_val * idf_v
            postings[term].append((doc_id, w))
            doc_square_sum[doc_id] += w * w

    doc_norm: dict[int, float] = {
        d: math.sqrt(s) if s > 0 else 0.0 for d, s in doc_square_sum.items()
    }
    return doc_norm, dict(postings)


def query_weights(
    query: str,
    df_map: dict[str, int],
    n_docs: int,
) -> tuple[dict[str, float], float]:
    """Веса запроса и ||q||."""
    tokens = [t for t in query.strip().lower().split() if t]
    if not tokens:
        return {}, 0.0
    cnt = Counter(tokens)
    max_tf = max(cnt.values())
    w: dict[str, float] = {}
    for term, tf in cnt.items():
        if term not in df_map:
            continue
        norm_tf = 0.5 + 0.5 * (tf / max_tf)
        idf_v = idf_smooth(df_map[term], n_docs)
        w[term] = norm_tf * idf_v
    sq = sum(v * v for v in w.values())
    q_norm = math.sqrt(sq) if sq > 0 else 0.0
    return w, q_norm


def search_cosine(
    q_weights: dict[str, float],
    q_norm: float,
    doc_norm: dict[int, float],
    postings: dict[str, list[tuple[int, float]]],
) -> list[tuple[int, float]]:
    if q_norm <= 0 or not q_weights:
        return []

    dot_acc: dict[int, float] = defaultdict(float)
    for term, qw in q_weights.items():
        for doc_id, w_td in postings.get(term, []):
            dot_acc[doc_id] += qw * w_td

    out: list[tuple[int, float]] = []
    for doc_id, dot in dot_acc.items():
        dn = doc_norm.get(doc_id, 0.0)
        if dn <= 0:
            continue
        cos = dot / (q_norm * dn)
        out.append((doc_id, cos))

    out.sort(key=lambda x: (-x[1], x[0]))
    return out


def format_results(rows: list[tuple[int, float]], top: int | None) -> None:
    if top is not None and top > 0:
        rows = rows[:top]
    if not rows:
        print("Нет релевантных документов (неизвестные термины или пустой запрос).")
        return
    print(f"{'doc_id':>8}  {'вес (cosine)':>14}")
    print("-" * 28)
    for doc_id, score in rows:
        print(f"{doc_id:8d}  {round_val(score):14.{DECIMALS}f}")


def cmd_search(args: argparse.Namespace) -> None:
    df_map = load_df(args.idf)
    n_docs = count_docs_from_tf(args.tf)
    if n_docs == 0 or not df_map:
        print("Нет данных. Сначала: python Task4/task4.py", file=sys.stderr)
        sys.exit(1)

    doc_norm, postings = load_vector_index(args.tf, df_map, n_docs)
    if not postings:
        print("Индекс пуст.", file=sys.stderr)
        sys.exit(1)

    w, qn = query_weights(args.query, df_map, n_docs)
    results = search_cosine(w, qn, doc_norm, postings)
    format_results(results, args.top)


def cmd_examples(args: argparse.Namespace) -> None:
    df_map = load_df(args.idf)
    n_docs = count_docs_from_tf(args.tf)
    if n_docs == 0 or not df_map:
        print("Нет данных.", file=sys.stderr)
        sys.exit(1)

    doc_norm, postings = load_vector_index(args.tf, df_map, n_docs)
    if not postings:
        print("Индекс пуст.", file=sys.stderr)
        sys.exit(1)

    w1, w2, w3 = args.w1.lower(), args.w2.lower(), args.w3.lower()
    queries: list[tuple[str, str]] = [
        (w1, "word1"),
        (w2, "word2"),
        (w3, "word3"),
        (f"{w1} {w2}", "word1 word2"),
        (f"{w1} {w3}", "word1 word3"),
        (f"{w2} {w3}", "word2 word3"),
        (f"{w1} {w2} {w3}", "word1 word2 word3"),
    ]

    for qtext, label in queries:
        print("=" * 60)
        print(f"Запрос [{label}]: {qtext!r}")
        print("=" * 60)
        w, qn = query_weights(qtext, df_map, n_docs)
        results = search_cosine(w, qn, doc_norm, postings)
        format_results(results, args.top)
        print()


def main() -> None:
    p = argparse.ArgumentParser(description="Векторный поиск по TF-IDF (Task5)")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("search", help="Один поисковый запрос (леммы через пробел)")
    ps.add_argument("--tf", default="Task4/tables/tf.tsv", help="tf.tsv из Task4")
    ps.add_argument("--idf", default="Task4/tables/idf.tsv", help="idf.tsv из Task4 (нужен df)")
    ps.add_argument("--query", "-q", required=True, help='Например: "книга" или "книга человек"')
    ps.add_argument("--top", type=int, default=0, help="Топ-N (0 = все)")
    ps.set_defaults(func=cmd_search)

    pe = sub.add_parser("examples", help="Примеры из условия (word1 … word3)")
    pe.add_argument("--tf", default="Task4/tables/tf.tsv")
    pe.add_argument("--idf", default="Task4/tables/idf.tsv")
    pe.add_argument("--w1", default="книга", help="лемма word1")
    pe.add_argument("--w2", default="человек", help="лемма word2")
    pe.add_argument("--w3", default="время", help="лемма word3")
    pe.add_argument("--top", type=int, default=15)
    pe.set_defaults(func=cmd_examples)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
