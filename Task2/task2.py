import argparse
import os
import re
import sys


RUS_WORD_RE = re.compile(r"^[А-Яа-яЁё]+$")


def load_stopwords(path: str) -> set[str]:
    stop = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w:
                stop.add(w.lower())
    return stop


def process_file(path_in: str, path_out: str, stopwords: set[str], natasha_pipe) -> None:
    with open(path_in, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    Doc = natasha_pipe["Doc"]
    segmenter = natasha_pipe["segmenter"]
    morph_tagger = natasha_pipe["morph_tagger"]
    morph_vocab = natasha_pipe["morph_vocab"]

    doc = Doc(text)
    doc.segment(segmenter)
    # tag_morph заполняет POS/FEATS, а лемму получаем отдельным шагом через token.lemmatize
    doc.tag_morph(morph_tagger)

    lemmas: list[str] = []
    for token in doc.tokens:
        w = getattr(token, "text", "") or ""
        if not RUS_WORD_RE.fullmatch(w):
            continue
        token.lemmatize(morph_vocab)
        lemma = getattr(token, "lemma", None)
        if not lemma:
            continue
        lemma_l = str(lemma).lower()
        if lemma_l in stopwords:
            continue
        lemmas.append(lemma_l)

    with open(path_out, "w", encoding="utf-8") as f:
        f.write(" ".join(lemmas))


def parse_args():
    p = argparse.ArgumentParser(description="Токенизация -> лемматизация -> стоп-слова (русский)")
    p.add_argument("--input", default="Task1/pages", help="Папка с исходными документами")
    p.add_argument("--output", default="Task2/processed_pages", help="Папка для сохранения обработанных документов")
    p.add_argument("--stopwords", default="Task2/stopwords_ru.txt", help="Файл со стоп-словами")
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Ограничить количество файлов для обработки (0 — все)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    try:
        from natasha import Doc, Segmenter, NewsEmbedding, NewsMorphTagger, MorphVocab
    except Exception as e:
        print(
            "Библиотека `natasha` не установлена или не импортируется.\n"
            "Сделай: `pip install -r requirements.txt` (или в виртуальном окружении).\n"
            f"Детали: {type(e).__name__}: {e}"
        )
        sys.exit(1)

    stopwords = load_stopwords(args.stopwords)

    in_dir = args.input
    out_dir = args.output
    os.makedirs(out_dir, exist_ok=True)

    # Наташа: сегментация + морфологическая разметка (с получением лемм)
    segmenter = Segmenter()
    emb = NewsEmbedding()
    morph_tagger = NewsMorphTagger(emb)
    morph_vocab = MorphVocab()

    natasha_pipe = {
        "Doc": Doc,
        "segmenter": segmenter,
        "morph_tagger": morph_tagger,
        "morph_vocab": morph_vocab,
    }

    # Ищем файлы вида N.txt
    files = []
    for name in os.listdir(in_dir):
        if not name.endswith(".txt"):
            continue
        stem = os.path.splitext(name)[0]
        if not stem.isdigit():
            continue
        files.append(int(stem))
    files.sort()

    if args.limit and args.limit > 0:
        files = files[: args.limit]

    for n in files:
        path_in = os.path.join(in_dir, f"{n}.txt")
        path_out = os.path.join(out_dir, f"{n}.txt")
        process_file(path_in, path_out, stopwords, natasha_pipe)
        print(f"Processed {n}")


if __name__ == "__main__":
    main()

