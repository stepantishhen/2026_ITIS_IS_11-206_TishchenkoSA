#!/usr/bin/env python3
"""
Задание №4: TF, IDF, TF-IDF по коллекции лемм (Task2/processed_pages).

TF: доля термина в документе — count(t,d) / |d|, где |d| — число токенов в документе.
IDF: log10(N / df(t)), N — число документов, df(t) — в скольких документах встречается термин.
TF-IDF(t,d) = TF(t,d) * IDF(t).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Any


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


def write_tf_csv(path: str, tf: dict[tuple[int, str], float]) -> None:
    rows = sorted(tf.keys(), key=lambda x: (x[0], x[1]))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["doc_id", "term", "tf"])
        for (doc_id, term) in rows:
            w.writerow([doc_id, term, f"{round_val(tf[(doc_id, term)]):.{DECIMALS}f}"])


def write_idf_csv(path: str, idf: dict[str, float], df: dict[str, int]) -> None:
    terms = sorted(idf.keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["term", "df", "idf"])
        for term in terms:
            w.writerow([term, df[term], f"{round_val(idf[term]):.{DECIMALS}f}"])


def write_tfidf_csv(
    path: str,
    tfidf: dict[tuple[int, str], float],
    tf: dict[tuple[int, str], float],
    idf: dict[str, float],
) -> None:
    keys = sorted(tfidf.keys(), key=lambda x: (x[0], -tfidf[x], x[1]))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["doc_id", "term", "tf", "idf", "tfidf"])
        for (doc_id, term) in keys:
            tfv = tf.get((doc_id, term), 0.0)
            idfv = idf.get(term, 0.0)
            tfidfv = tfidf[(doc_id, term)]
            w.writerow(
                [
                    doc_id,
                    term,
                    f"{round_val(tfv):.{DECIMALS}f}",
                    f"{round_val(idfv):.{DECIMALS}f}",
                    f"{round_val(tfidfv):.{DECIMALS}f}",
                ]
            )


def md_table(headers: list[str], rows: list[list[Any]], col_widths: list[int] | None = None) -> str:
    """Простая markdown-таблица."""
    if not rows:
        return "_нет данных_\n"
    lines = []
    lines.append("| " + " | ".join(str(h) for h in headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines) + "\n"


def write_preview_md(
    path: str,
    n_docs: int,
    idf: dict[str, float],
    df: dict[str, int],
    tf: dict[tuple[int, str], float],
    tfidf: dict[tuple[int, str], float],
    preview_terms: int,
    preview_docs: int,
) -> None:
    """Краткий отчёт с фрагментами таблиц для просмотра в Markdown."""
    lines: list[str] = []
    lines.append("# TF, IDF, TF-IDF — фрагменты таблиц\n")
    lines.append(f"- Число документов **N = {n_docs}**.\n")
    lines.append(f"- Округление: **{DECIMALS}** знаков после запятой.\n")
    lines.append("\n## IDF (первые термины по алфавиту)\n\n")

    idf_sorted = sorted(idf.items(), key=lambda x: x[0])[:preview_terms]
    rows = [[t, df[t], f"{round_val(v):.{DECIMALS}f}"] for t, v in idf_sorted]
    lines.append(md_table(["term", "df", "idf"], rows))

    lines.append("\n## IDF (самые редкие термины — наибольший idf, затем по алфавиту)\n\n")
    rare = sorted(idf.items(), key=lambda x: (-x[1], x[0]))[:preview_terms]
    rows = [[t, df[t], f"{round_val(v):.{DECIMALS}f}"] for t, v in rare]
    lines.append(md_table(["term", "df", "idf"], rows))

    lines.append("\n## TF (пример: первые документы, до нескольких терминов)\n\n")
    doc_ids = sorted(set(d for d, _ in tf.keys()))[:preview_docs]
    for did in doc_ids:
        pairs = sorted([(t, tf[(did, t)]) for (d, t) in tf if d == did], key=lambda x: -x[1])[
            :preview_terms
        ]
        if not pairs:
            continue
        lines.append(f"### Документ `{did}.txt`\n\n")
        rows = [[t, f"{round_val(v):.{DECIMALS}f}"] for t, v in pairs]
        lines.append(md_table(["term", "tf"], rows))
        lines.append("\n")

    lines.append("## TF-IDF (топ терминов по весу в выбранных документах)\n\n")
    for did in doc_ids:
        pairs = [
            (t, tfidf[(did, t)])
            for (d, t) in tfidf
            if d == did
        ]
        pairs.sort(key=lambda x: -x[1])
        pairs = pairs[:preview_terms]
        if not pairs:
            continue
        rows = []
        for t, val in pairs:
            idfv = idf.get(t, 0.0)
            tfv = tf.get((did, t), 0.0)
            rows.append(
                [
                    t,
                    f"{round_val(tfv):.{DECIMALS}f}",
                    f"{round_val(idfv):.{DECIMALS}f}",
                    f"{round_val(val):.{DECIMALS}f}",
                ]
            )
        lines.append(f"### Документ `{did}.txt`\n\n")
        lines.append(md_table(["term", "tf", "idf", "tfidf"], rows))
        lines.append("\n")

    lines.append(
        "\nПолные таблицы сохранены в TSV (разделитель табуляция): "
        "`tf.tsv`, `idf.tsv`, `tfidf.tsv`.\n"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description="TF, IDF, TF-IDF по коллекции лемм")
    p.add_argument("--input", default="Task2/processed_pages", help="Папка с N.txt (леммы)")
    p.add_argument(
        "--output-dir",
        default="Task4/tables",
        help="Каталог для TSV и preview.md",
    )
    p.add_argument("--preview-terms", type=int, default=15, help="Строк в превью на блок")
    p.add_argument("--preview-docs", type=int, default=3, help="Сколько документов показать в превью TF/TF-IDF")
    args = p.parse_args()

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

    tf_path = os.path.join(args.output_dir, "tf.tsv")
    idf_path = os.path.join(args.output_dir, "idf.tsv")
    tfidf_path = os.path.join(args.output_dir, "tfidf.tsv")
    preview_path = os.path.join(args.output_dir, "preview.md")

    write_tf_csv(tf_path, tf)
    write_idf_csv(idf_path, idf, df)
    write_tfidf_csv(tfidf_path, tfidf, tf, idf)
    write_preview_md(
        preview_path,
        n_docs,
        idf,
        df,
        tf,
        tfidf,
        preview_terms=args.preview_terms,
        preview_docs=args.preview_docs,
    )

    print(f"Документов: {n_docs}")
    print(f"Уникальных терминов (с df): {len(idf)}")
    print(f"Ненулевых пар (doc, term) для TF/TF-IDF: {len(tf)}")
    print(f"Сохранено:")
    print(f"  {tf_path}")
    print(f"  {idf_path}")
    print(f"  {tfidf_path}")
    print(f"  {preview_path}")


if __name__ == "__main__":
    main()
