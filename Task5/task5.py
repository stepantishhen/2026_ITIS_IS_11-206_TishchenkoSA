#!/usr/bin/env python3
"""
Задание №5: векторный поиск по TF-IDF — результаты примеров сохраняются в Excel (.xlsx).

Индекс строится по коллекции лемм (Task2/processed_pages), см. Task4/task4.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
from collections import Counter, defaultdict

from openpyxl import Workbook

DECIMALS = 6


def round_val(x: float) -> float:
    return round(x, DECIMALS)


def _load_task4():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.normpath(os.path.join(here, "..", "Task4", "task4.py"))
    spec = importlib.util.spec_from_file_location("task4_metrics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не найден {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def idf_smooth(df_t: int, n_docs: int) -> float:
    return math.log10(1.0 + n_docs / (df_t + 1))


def build_vector_index_from_tf(
    tf: dict[tuple[int, str], float],
    df_map: dict[str, int],
    n_docs: int,
) -> tuple[dict[int, float], dict[str, list[tuple[int, float]]]]:
    doc_square_sum: dict[int, float] = defaultdict(float)
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)

    for (doc_id, term), tf_val in tf.items():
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


def _load_corpus_index(corpus: str):
    t4 = _load_task4()
    docs_tokens, n_docs = t4.load_corpus(corpus)
    tf = t4.compute_tf(docs_tokens)
    df_map = t4.compute_df(set(tf.keys()))
    doc_norm, postings = build_vector_index_from_tf(tf, df_map, n_docs)
    return n_docs, df_map, doc_norm, postings


def write_examples_xlsx(
    path: str,
    rows: list[tuple[str, str, int, list[tuple[int, float]]]],
    top: int,
) -> None:
    """rows: (label, query, total_found, top_results)."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Примеры"

    headers = ["пример", "запрос", "всего_найдено"]
    for i in range(1, top + 1):
        headers.append(f"doc_{i}")
        headers.append(f"cos_{i}")
    ws.append(headers)

    for label, qtext, total, results in rows:
        take = results[:top]
        row: list = [label, qtext, total]
        for i in range(top):
            if i < len(take):
                doc_id, score = take[i]
                row.append(doc_id)
                row.append(round_val(score))
            else:
                row.append("")
                row.append("")

        ws.append(row)

    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    wb.save(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Векторный поиск: таблица примеров в Excel")
    p.add_argument(
        "-o",
        "--output",
        default="Task5/vector_search.xlsx",
        help="Путь к файлу .xlsx",
    )
    p.add_argument("--corpus", default="Task2/processed_pages", help="Папка с N.txt (леммы)")
    p.add_argument("--w1", default="книга", help="лемма word1")
    p.add_argument("--w2", default="человек", help="лемма word2")
    p.add_argument("--w3", default="время", help="лемма word3")
    p.add_argument("--top", type=int, default=100, help="Сколько документов в строке (колонки doc_i, cos_i)")
    args = p.parse_args()

    try:
        n_docs, df_map, doc_norm, postings = _load_corpus_index(args.corpus)
    except Exception as e:
        print(f"Ошибка загрузки коллекции: {e}", file=sys.stderr)
        sys.exit(1)

    if n_docs == 0 or not df_map or not postings:
        print("Нет данных в коллекции.", file=sys.stderr)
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

    table_rows: list[tuple[str, str, int, list[tuple[int, float]]]] = []
    for qtext, label in queries:
        w, qn = query_weights(qtext, df_map, n_docs)
        results = search_cosine(w, qn, doc_norm, postings)
        table_rows.append((label, qtext, len(results), results))

    write_examples_xlsx(args.output, table_rows, args.top)
    print(f"Сохранено: {args.output}")


if __name__ == "__main__":
    main()
