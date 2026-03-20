import os
import re
import asyncio
import requests
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse


DEFAULT_START_URL = "https://www.100bestbooks.ru/"
MAX_PAGES = 100  # минимум 100 страниц
MIN_WORDS = 1000  # минимум 1000 слов в каждой странице
OUTPUT_DIR = "pages"  # папка для файлов страниц
INDEX_FILE = "index.txt"  # файл со ссылками

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SimpleLitresCrawler/1.0)"
}


class VisibleTextExtractor(HTMLParser):
    """Извлекает видимый текст из HTML (пропускает script/style/noscript)."""

    def __init__(self) -> None:
        super().__init__()
        self._ignore_depth = 0
        self._parts: list[str] = []
        self._ignore_tags = {"script", "style", "noscript"}
        self._break_tags = {"br", "p", "div", "h1", "h2", "h3", "li", "tr"}

    def handle_starttag(self, tag, attrs):
        tag_l = tag.lower()
        if tag_l in self._ignore_tags:
            self._ignore_depth += 1
            return
        if self._ignore_depth == 0 and tag_l in self._break_tags:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        tag_l = tag.lower()
        if tag_l in self._ignore_tags:
            self._ignore_depth = max(0, self._ignore_depth - 1)

    def handle_data(self, data):
        if self._ignore_depth != 0:
            return
        if not data:
            return
        self._parts.append(data)

    def get_text(self) -> str:
        text = "".join(self._parts)
        # Нормализация пробелов: сохраним переносы строк, но уберём “мусорные” пробелы.
        text = re.sub(r"[ \t\r\f\v]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def count_russian_words(text: str) -> int:
    return len(re.findall(r"[А-Яа-яЁё]{2,}", text))


def html_to_text(html: str) -> str:
    parser = VisibleTextExtractor()
    parser.feed(html)
    return parser.get_text()


HREF_TARGET_RE = re.compile(
    r"""href\s*=\s*(['"])([^'"]*(?:item_info\.php|read_book\.php)[^'"]*)\1""",
    re.IGNORECASE,
)


def extract_links(html: str, base_url: str):
    for m in HREF_TARGET_RE.finditer(html):
        href = (m.group(2) or "").strip()
        if not href:
            continue
        # ignore non-web links
        if href.startswith(("javascript:", "mailto:", "tel:")):
            continue
        yield urljoin(base_url, href)


def normalize_spaces(text: str) -> str:
    # Требование “без HTML”: убираем переносы/двойные пробелы, оставляем обычный текст.
    return re.sub(r"\s+", " ", text).strip()


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Краулер русских текстов (без HTML)")
    parser.add_argument(
        "start_urls",
        nargs="*",
        help="Входные URL (несколько адресов) с которых начинаем обход",
    )
    parser.add_argument("--out", default=OUTPUT_DIR, help="Папка для сохранения pages/*.txt")
    parser.add_argument("--max-pages", type=int, default=MAX_PAGES, help="Сколько текстовых страниц сохранить")
    parser.add_argument("--min-words", type=int, default=MIN_WORDS, help="Минимум слов в каждой сохранённой странице")
    parser.add_argument("--index", default=INDEX_FILE, help="Файл index.txt (номер + ссылка)")
    parser.add_argument("--concurrency", type=int, default=8, help="Сколько запросов делать параллельно")
    parser.add_argument("--delay", type=float, default=0.2, help="Пауза (сек) после обработки каждой страницы-HTML")
    return parser.parse_args()


def is_valid_link(url: str, domain: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.netloc != domain:
        return False

    path_l = parsed.path.lower()

    skip_ext = (
        ".jpg",
        ".jpeg",
        ".png",
        ".svg",
        ".css",
        ".js",
        ".pdf",
        ".zip",
        ".mp3",
        ".mp4",
        ".gif",
        ".exe",
        ".woff",
        ".woff2",
    )
    if any(path_l.endswith(ext) for ext in skip_ext):
        return False

    bad_paths = [
        "/search",
        "/cart",
        "/login",
        "/register",
        "/favorites",
        "/profile",
        "/order",
        "/checkout",
        "/add_item.php",
        "/report_error.php",
    ]
    for bad in bad_paths:
        if path_l.startswith(bad):
            return False

    # item_info.php — промежуточная страница, read_book.php — целевая “страница текста”
    return ("item_info.php" in path_l) or ("read_book.php" in path_l)


def is_target_text_page(url: str) -> bool:
    return "read_book.php" in urlparse(url).path


def _fetch_html_sync(url: str) -> str | None:
    """Синхронный HTTP-запрос (запускается в поток через asyncio.to_thread)."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        ctype = resp.headers.get("Content-Type", "")
        if "text/html" not in ctype:
            return None
        return resp.text
    except Exception:
        return None


def _save_text_sync(filepath: str, text: str) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)


async def crawl_async(
    start_urls,
    out_dir: str,
    max_pages: int,
    min_words: int,
    index_path: str,
    concurrency: int,
    delay: float,
):
    if not start_urls:
        start_urls = [DEFAULT_START_URL]

    domain = urlparse(start_urls[0]).netloc
    os.makedirs(out_dir, exist_ok=True)

    queue: asyncio.Queue[str] = asyncio.Queue()
    seen: set[str] = set()  # всё, что уже поставили в очередь
    seen_lock = asyncio.Lock()

    save_count = 0
    save_lock = asyncio.Lock()
    index_map: dict[int, str] = {}  # номер -> url

    active_fetches = 0
    active_lock = asyncio.Lock()

    fetch_sem = asyncio.Semaphore(concurrency)
    stop_event = asyncio.Event()

    async def enqueue_links_from_html(html: str, base_url: str) -> None:
        # Добавляем в очередь только item_info/read_book страницы, иначе очередь раздувается.
        for link in extract_links(html, base_url):
            if not is_valid_link(link, domain):
                continue
            async with seen_lock:
                if link in seen:
                    continue
                seen.add(link)
            await queue.put(link)

    async def worker() -> None:
        nonlocal save_count, active_fetches
        while True:
            if stop_event.is_set():
                return

            try:
                url = await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                # Если очередь пуста и никто не качает — выходим.
                async with active_lock:
                    af = active_fetches
                if queue.empty() and af == 0:
                    return
                continue

            async with active_lock:
                active_fetches += 1

            async with fetch_sem:
                html = await asyncio.to_thread(_fetch_html_sync, url)

            # обработка ответа + раздача дочерних ссылок
            if html is not None:
                await enqueue_links_from_html(html, url)

                if is_target_text_page(url):
                    text = normalize_spaces(html_to_text(html))
                    words = count_russian_words(text)
                    if words >= min_words:
                        n = None
                        async with save_lock:
                            if save_count >= max_pages:
                                stop_event.set()
                            else:
                                save_count += 1
                                n = save_count
                                index_map[n] = url

                        if n is not None:
                            filepath = os.path.join(out_dir, f"{n}.txt")
                            await asyncio.to_thread(_save_text_sync, filepath, text)
                            print(f"[{n}] Saved: {url}")
                            if n >= max_pages:
                                stop_event.set()
                    else:
                        print(f"[skip] Too short ({words} words): {url}")

            async with active_lock:
                active_fetches -= 1

            if delay > 0:
                await asyncio.sleep(delay)

            queue.task_done()

    # стартовая инициализация очереди
    for u in start_urls:
        if not u:
            continue
        parsed = urlparse(u)
        if parsed.netloc != domain:
            raise ValueError("Все входные URL должны быть на одном домене.")
        seen.add(u)
        await queue.put(u)

    workers_n = max(1, min(concurrency, max_pages))
    workers = [asyncio.create_task(worker()) for _ in range(workers_n)]

    # основной цикл ожидания: останавливаемся либо когда набрали max_pages, либо когда очередь исчерпалась
    while True:
        if stop_event.is_set():
            break
        if queue.empty():
            async with active_lock:
                if active_fetches == 0:
                    break
        await asyncio.sleep(0.5)

    # корректно завершаем воркеры
    stop_event.set()
    for t in workers:
        t.cancel()
    await asyncio.gather(*workers, return_exceptions=True)

    # index.txt: сортируем по номеру (чтобы файл был стабильный)
    with open(index_path, "w", encoding="utf-8") as idx:
        for n in sorted(index_map.keys()):
            idx.write(f"{n} {index_map[n]}\n")

    print(f"Finished. Saved pages: {len(index_map)}")


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(
        crawl_async(
            start_urls=args.start_urls,
            out_dir=args.out,
            max_pages=args.max_pages,
            min_words=args.min_words,
            index_path=args.index,
            concurrency=args.concurrency,
            delay=args.delay,
        )
    )