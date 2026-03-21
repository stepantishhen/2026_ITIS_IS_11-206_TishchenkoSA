#!/usr/bin/env python3
"""
Задание №3: инвертированный индекс по коллекции лемм и булев поиск.

Индекс строится по файлам вида N.txt (леммы через пробел), как в Task2/processed_pages.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Iterator
from typing import Any


# --- инвертированный индекс: term -> set(doc_id) ---


def load_documents_dir(input_dir: str) -> dict[int, set[str]]:
    """Читает все N.txt, возвращает doc_id -> множество терминов (лемм)."""
    docs: dict[int, set[str]] = {}
    for name in os.listdir(input_dir):
        if not name.endswith(".txt"):
            continue
        stem = os.path.splitext(name)[0]
        if not stem.isdigit():
            continue
        doc_id = int(stem)
        path = os.path.join(input_dir, name)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        terms = {t for t in text.split() if t}
        docs[doc_id] = terms
    return docs


def build_inverted_index(docs: dict[int, set[str]]) -> dict[str, set[int]]:
    inv: dict[str, set[int]] = {}
    for doc_id, terms in docs.items():
        for t in terms:
            inv.setdefault(t, set()).add(doc_id)
    return inv


def save_inverted_index(inv: dict[str, set[int]], path: str) -> None:
    """Сохраняет индекс: термины по алфавиту, в строке — отсортированные id документов."""
    lines: list[str] = []
    for term in sorted(inv.keys(), key=str):
        ids = sorted(inv[term])
        lines.append(f"{term}\t{' '.join(str(i) for i in ids)}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        if lines:
            f.write("\n")


def load_inverted_index(path: str) -> dict[str, set[int]]:
    inv: dict[str, set[int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            term, rest = parts[0].strip(), parts[1].strip()
            if not term:
                continue
            ids = {int(x) for x in rest.split() if x.isdigit()}
            inv[term] = ids
    return inv


def all_doc_ids(inv: dict[str, set[int]]) -> set[int]:
    s: set[int] = set()
    for ids in inv.values():
        s |= ids
    return s


# --- нормализация запроса: русские И, ИЛИ, НЕ -> символы ---


def normalize_query_russian(q: str) -> str:
    s = q.strip()
    # ИЛИ раньше одиночного И
    s = re.sub(r"(?i)\bИЛИ\b", "|", s)
    s = re.sub(r"(?i)\bИ\b", "&", s)
    # НЕ слово -> !слово (унарное отрицание)
    s = re.sub(r"(?i)\bНЕ\s+", "!", s)
    return s


# --- лексер и парсер булева выражения ---
# Приоритет: ! (унарный) > & > |
# Скобки как обычно


TOKEN_WORD = "WORD"
TOKEN_OP = "OP"  # & | ! ( )


def tokenize(expr: str) -> list[tuple[str, str]]:
    """Токены: (TOKEN_WORD, lemma), (TOKEN_OP, один из &|!())."""
    s = normalize_query_russian(expr)
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c in "()&|!":
            tokens.append((TOKEN_OP, c))
            i += 1
            continue
        # слово: кириллица (леммы как в индексе)
        j = i
        while j < n and not s[j].isspace() and s[j] not in "()&|!":
            j += 1
        word = s[i:j].lower()
        if word:
            tokens.append((TOKEN_WORD, word))
        i = j
    return tokens


class Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        if self.pos >= len(self.tokens):
            return None
        return self.tokens[self.pos]

    def consume(self, expected_op: str | None = None) -> tuple[str, str]:
        t = self.peek()
        if t is None:
            raise ValueError("Неожиданный конец выражения")
        if expected_op is not None and t[1] != expected_op:
            raise ValueError(f"Ожидалось {expected_op!r}, получено {t[1]!r}")
        self.pos += 1
        return t

    def parse(self) -> Any:
        node = self.parse_or()
        if self.peek() is not None:
            raise ValueError("Лишние символы в конце выражения")
        return node

    def parse_or(self) -> Any:
        left = self.parse_and()
        while True:
            t = self.peek()
            if t and t[0] == TOKEN_OP and t[1] == "|":
                self.consume("|")
                right = self.parse_and()
                left = ("|", left, right)
            else:
                break
        return left

    def parse_and(self) -> Any:
        left = self.parse_not()
        while True:
            t = self.peek()
            if t and t[0] == TOKEN_OP and t[1] == "&":
                self.consume("&")
                right = self.parse_not()
                left = ("&", left, right)
            else:
                break
        return left

    def parse_not(self) -> Any:
        t = self.peek()
        if t and t[0] == TOKEN_OP and t[1] == "!":
            self.consume("!")
            inner = self.parse_not()
            return ("!", inner)
        return self.parse_primary()

    def parse_primary(self) -> Any:
        t = self.peek()
        if t is None:
            raise ValueError("Неожиданный конец выражения")
        if t[0] == TOKEN_OP and t[1] == "(":
            self.consume("(")
            node = self.parse_or()
            self.consume(")")
            return node
        if t[0] == TOKEN_WORD:
            self.consume()
            return ("term", t[1])
        raise ValueError(f"Ожидалось слово или '(', получено {t!r}")


def eval_ast(
    node: Any,
    inv: dict[str, set[int]],
    universe: set[int],
) -> set[int]:
    if node[0] == "term":
        term = node[1]
        return set(inv.get(term, set()))
    if node[0] == "!":
        return universe - eval_ast(node[1], inv, universe)
    if node[0] == "&":
        return eval_ast(node[1], inv, universe) & eval_ast(node[2], inv, universe)
    if node[0] == "|":
        return eval_ast(node[1], inv, universe) | eval_ast(node[2], inv, universe)
    raise ValueError(f"Неизвестный узел: {node!r}")


def search_boolean(expr: str, inv: dict[str, set[int]], universe: set[int]) -> set[int]:
    tokens = tokenize(expr)
    if not tokens:
        return set()
    ast = Parser(tokens).parse()
    return eval_ast(ast, inv, universe)


def cmd_build(args: argparse.Namespace) -> None:
    docs = load_documents_dir(args.input)
    if not docs:
        print("Нет документов в указанной папке.", file=sys.stderr)
        sys.exit(1)
    inv = build_inverted_index(docs)
    save_inverted_index(inv, args.output)
    print(f"Сохранён инвертированный индекс: {args.output} ({len(inv)} терминов, {len(docs)} документов)")


def cmd_search(args: argparse.Namespace) -> None:
    inv = load_inverted_index(args.index)
    universe = all_doc_ids(inv)
    if not universe:
        print("Индекс пуст.", file=sys.stderr)
        sys.exit(1)
    result = search_boolean(args.query, inv, universe)
    out = sorted(result)
    if args.ids_only:
        print(" ".join(str(x) for x in out))
    else:
        print(f"Найдено документов: {len(out)}")
        print(" ".join(str(x) for x in out))


def run_examples(
    inv: dict[str, set[int]],
    universe: set[int],
    w1: str,
    w2: str,
    w3: str,
    include_russian: bool,
) -> str:
    """Текст отчёта: примеры с символами &|! и опционально с И/ИЛИ/НЕ."""
    lines: list[str] = []
    lines.append(f"Термины (леммы): word1={w1!r}, word2={w2!r}, word3={w3!r}\n")

    examples: list[tuple[str, str]] = [
        (f"{w1} & {w2} & {w3}", "word1 & word2 & word3"),
        (f"{w1} & {w2} & !{w3}", "word1 & word2 & !word3"),
        (f"{w1} & {w2} | {w3}", "word1 & word2 | word3"),
        (f"{w1} & !{w2} | !{w3}", "word1 & !word2 | !word3"),
        (f"{w1} | {w2} | {w3}", "word1 | word2 | word3"),
    ]
    if include_russian:
        examples += [
            (f"{w1} И {w2} И {w3}", "word1 И word2 И word3"),
            (f"{w1} И {w2} И !{w3}", "word1 И word2 И !word3"),
            (f"{w1} И {w2} ИЛИ {w3}", "word1 И word2 ИЛИ word3"),
            (f"{w1} И !{w2} ИЛИ !{w3}", "word1 И !word2 ИЛИ !word3"),
            (f"{w1} ИЛИ {w2} ИЛИ {w3}", "word1 ИЛИ word2 ИЛИ word3"),
        ]

    for expr, label in examples:
        lines.append(f"### [{label}]\n")
        lines.append(f"- Запрос: `{expr}`\n")
        try:
            r = search_boolean(expr, inv, universe)
            ids = sorted(r)
            lines.append(f"- Найдено документов: **{len(ids)}**\n")
            preview = " ".join(map(str, ids[:200]))
            if len(ids) > 200:
                preview += f" … (ещё {len(ids) - 200})"
            lines.append(f"- id: {preview if ids else '(пусто)'}\n\n")
        except Exception as e:
            lines.append(f"- Ошибка: {e}\n\n")

    return "".join(lines)


def cmd_examples(args: argparse.Namespace) -> None:
    """Примеры из задания: одни и те же word1, word2, word3."""
    inv = load_inverted_index(args.index)
    universe = all_doc_ids(inv)
    w1, w2, w3 = args.w1.lower(), args.w2.lower(), args.w3.lower()

    text = run_examples(inv, universe, w1, w2, w3, include_russian=args.with_russian)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write("# Результаты булева поиска (примеры из задания)\n\n")
            f.write(text)
        print(f"Сохранено: {args.output}")


def main() -> None:
    p = argparse.ArgumentParser(description="Инвертированный индекс и булев поиск (Task3)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Построить индекс из папки с леммами")
    pb.add_argument("--input", default="Task2/processed_pages", help="Папка с N.txt (леммы)")
    pb.add_argument(
        "--output",
        default="Task3/inverted_index.txt",
        help="Файл для сохранения индекса (термины по алфавиту)",
    )
    pb.set_defaults(func=cmd_build)

    ps = sub.add_parser("search", help="Поиск по запросу")
    ps.add_argument("--index", default="Task3/inverted_index.txt", help="Файл индекса")
    ps.add_argument("--query", "-q", required=True, help="Булево выражение: & | ! ( ) и слова-леммы")
    ps.add_argument("--ids-only", action="store_true", help="Только id через пробел")
    ps.set_defaults(func=cmd_search)

    pe = sub.add_parser("examples", help="Примеры из задания (&|! и опционально И/ИЛИ/НЕ)")
    pe.add_argument("--index", default="Task3/inverted_index.txt", help="Файл индекса")
    pe.add_argument("--w1", default="книга", help="лемма word1")
    pe.add_argument("--w2", default="человек", help="лемма word2")
    pe.add_argument("--w3", default="время", help="лемма word3")
    pe.add_argument(
        "--with-russian",
        action="store_true",
        help="Дополнительно вывести те же 5 примеров с операторами И, ИЛИ, НЕ",
    )
    pe.add_argument(
        "--output",
        "-o",
        default="",
        help="Сохранить результаты в Markdown-файл (например Task3/examples_results.md)",
    )
    pe.set_defaults(func=cmd_examples)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
