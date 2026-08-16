# src/reelindex/cli.py
"""Командная строка: индексация, поиск, сборка ролика, статус.

Поиск и сборка не создают Embedder (загрузка весов CLIP — секунды), пока не
убедились, что в EmbeddingStore вообще что-то есть: на пустом индексе это
даёт мгновенный и понятный ответ вместо долгой загрузки модели ради
заведомо пустой выдачи.
"""
import argparse
import json
import sys
from pathlib import Path

from .assemble import hits_to_edl, render
from .cleanup import clean_proxies
from .config import Config
from .embed import Embedder, pick_device
from .embstore import EmbeddingStore
from .pipeline import index_folder
from .search import search
from .store import Store


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default="index.db", help="путь к базе индекса")
    parser.add_argument("--work", default="work", help="рабочий каталог (прокси, эмбеддинги)")
    parser.add_argument("--model", default="models/ggml-small.bin",
                         help="путь к весам whisper.cpp")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reelindex")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="проиндексировать папку")
    p_index.add_argument("folder")
    _common(p_index)

    p_search = sub.add_parser("search", help="найти отрезки по текстовому запросу")
    p_search.add_argument("query")
    p_search.add_argument("--limit", type=int, default=20)
    p_search.add_argument("--min-blur", type=float, default=None)
    p_search.add_argument("--min-duration", type=float, default=None)
    _common(p_search)

    p_cut = sub.add_parser("cut", help="собрать черновой ролик по запросу")
    p_cut.add_argument("query")
    p_cut.add_argument("-o", "--output", default="out.mp4")
    p_cut.add_argument("--limit", type=int, default=8)
    p_cut.add_argument("--music", default=None)
    _common(p_cut)

    p_status = sub.add_parser("status", help="показать состояние индекса")
    _common(p_status)

    p_clean = sub.add_parser(
        "clean-proxy",
        help="удалить прокси-кэш (видео+аудио) для файлов с завершёнными этапами",
    )
    _common(p_clean)

    args = parser.parse_args(argv)
    cfg = Config()

    if args.command == "index":
        store = Store.connect(args.db)
        summary = index_folder(store, args.folder, args.work, cfg, args.model)
        # Печатаем успешные и ошибочные раздельно и всегда явно (а не
        # только когда ошибки есть) — раньше здесь печаталось общее число
        # найденных файлов, что делало полный провал неотличимым от успеха.
        print(f"проиндексировано файлов: {summary.succeeded} успешно, "
              f"{summary.failed} с ошибками")
        return 1 if summary.failed else 0

    # status/search/cut только читают. Store.connect создаёт файл базы сам
    # (это делает sqlite3.connect), а EmbeddingStore.open создаёт рабочий
    # каталог и пустой файл эмбеддингов — оба вызова нельзя делать вслепую,
    # иначе `reelindex search "..."` без явных --db/--work в пустом каталоге
    # молча оставляет там 65 КБ базы с полной схемой и work/. Раз базы на
    # диске ещё нет, значит `index` ни разу не запускался — сообщаем и
    # выходим, не создав ни файла.
    db_path = Path(args.db)
    if not db_path.exists():
        print(f"ничего не найдено: индекс пуст, база {db_path} ещё не создана "
              f"(сначала выполните `reelindex index`)")
        return 0
    store = Store.connect(args.db)

    if args.command == "clean-proxy":
        # Прокси проектируется как удаляемый кэш (см. спецификацию):
        # метрики, эмбеддинги и расшифровка уже в индексе, финальная
        # нарезка всегда идёт из media.path — оригинала, не из прокси.
        # Чистим только media, у которых shots/frames/speech/asr завершены
        # — файлам, ещё не прошедшим индексацию, прокси нужен.
        cleaned, freed_bytes = clean_proxies(store, cfg)
        freed_mb = freed_bytes / (1024 * 1024)
        print(f"прокси-кэш удалён у {cleaned} файлов, освобождено {freed_mb:.1f} МБ")
        return 0

    if args.command == "status":
        rows = store.list_media()
        if not rows:
            print("индекс пуст")
            return 0
        for row in rows:
            stages = store.conn.execute(
                "SELECT stage, status FROM jobs WHERE media_id = ? ORDER BY stage",
                (row["id"],),
            ).fetchall()
            marks = " ".join(f"{s['stage']}={s['status']}" for s in stages)
            flag = f"  [{row['flags']}]" if row["flags"] else ""
            print(f"{Path(row['path']).name}: {marks}{flag}")
        return 0

    # search и cut: до загрузки CLIP убеждаемся, что индексировать вообще
    # есть что — на пустом эмбеддинг-хранилище это мгновенный честный ответ.
    # Тот же принцип, что и с базой выше: если файла эмбеддингов ещё нет,
    # EmbeddingStore.open не должен его create-ить только ради проверки —
    # пустоту видно и по отсутствию файла на диске.
    emb_path = Path(args.work) / "embeddings.npy"
    if not emb_path.exists():
        print("ничего не найдено: индекс пуст")
        return 0
    emb_store = EmbeddingStore.open(emb_path, cfg.embedding_dim)
    if len(emb_store) == 0:
        print("ничего не найдено: индекс пуст")
        return 0

    embedder = Embedder.load(cfg, pick_device())
    hits = search(store, emb_store, embedder, args.query, cfg,
                  min_blur=getattr(args, "min_blur", None),
                  min_duration=getattr(args, "min_duration", None),
                  limit=args.limit)
    if not hits:
        print(f"ничего не найдено выше порога {cfg.similarity_threshold}")
        return 0

    if args.command == "search":
        for hit in hits:
            print(f"{hit.score:.3f}  {Path(hit.media_path).name}  "
                  f"{hit.start_s:.1f}-{hit.end_s:.1f}s  лучший кадр {hit.best_t_s:.1f}s")
        return 0

    edl = hits_to_edl(store, hits, cfg)
    out = render(edl, args.output, cfg, music_path=args.music)
    print(json.dumps(edl, ensure_ascii=False, indent=1))
    print(f"собрано: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
