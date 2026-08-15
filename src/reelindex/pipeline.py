# src/reelindex/pipeline.py
"""Оркестрация конвейера: один проход по архиву, собирающий этапы задач 2–10.

Единый проход `iter_frames` кормит и метрики качества (quality.measure), и
эмбеддинги (embed.Embedder) — «декодировать один раз, раздать кадры всем
анализаторам». Отдельные проходы по видео на каждую фичу были бы чистой
потерей: декод доминирует над стоимостью метрики (при росте числа кадров в
24 раза время растёт на 4%).

Возобновляемость — вторая причина существования этого модуля. Обход
сточасового архива займёт часы и будет прерван: закроется крышка, кончится
место, попадётся битый файл. Статус пары (media_id, stage) в таблице jobs
превращает повторный запуск в продолжение, а не в начало заново: этап
пропускается, если его статус уже "done" (для asr — ещё и "skipped").
Ошибка одного файла пишется в jobs и не прерывает обход остальных. Это не
редкая гонка, а гарантированный исход любого прерывания посреди этапа
кадров — поэтому `_index_frames` перед стартом чистит уже вставленные
строки этого media_id (тем же приёмом, что store_speech/store_transcript).
Дописываемый файл эмбеддингов при этом не откатывается: векторы прерванного
прогона остаются на диске ничем не адресуемыми — они не портят данные (ни
одна строка `frames` на них не сошлётся), только занимают место.
"""
from dataclasses import dataclass
from pathlib import Path

from .asr import store_transcript
from .config import Config
from .embed import Embedder, pick_device
from .embstore import EmbeddingStore
from .frames import iter_frames
from .ingest import ingest_folder
from .proxy import make_proxy
from .quality import measure
from .shots import store_shots
from .speech import store_speech
from .store import Store


def _run_stage(store: Store, media_id: int, stage: str, fn) -> None:
    """Обернуть вызов одного этапа: поймать исключение, записать его в jobs
    под именем именно этого этапа и перевыбросить дальше.

    Без этого шва по базе не было бы видно, где именно лёг конкретный файл:
    make_proxy при неразбираемом исходнике выпускает CalledProcessError
    наружу, не выставив статус этапа сам (как это делают store_shots,
    store_speech и store_transcript при успехе). Ловим здесь широкий
    Exception, а не только CalledProcessError, — тем же путём проходит,
    например, ValueError из detect_speech при неподдерживаемой частоте
    дискретизации: обход папки не должен от него умирать целиком, а стадия,
    на которой это произошло, должна быть видна в jobs.
    """
    try:
        fn()
    except Exception as exc:
        store.set_job(media_id, stage, "error", error=repr(exc))
        raise


def _shot_lookup(store: Store, media_id: int) -> list[tuple[float, float, int]]:
    rows = store.conn.execute(
        "SELECT id, start_s, end_s FROM shots WHERE media_id = ? ORDER BY start_s",
        (media_id,),
    ).fetchall()
    return [(r["start_s"], r["end_s"], r["id"]) for r in rows]


def _shot_at(lookup: list[tuple[float, float, int]], t_s: float) -> int | None:
    for start, end, shot_id in lookup:
        if start <= t_s < end:
            return shot_id
    # кадр после последней границы (округление длительности) — относим к
    # последнему плану, а не оставляем без shot_id
    return lookup[-1][2] if lookup else None


def _index_frames(store: Store, media_id: int, proxy: Path,
                   emb_store: EmbeddingStore, embedder: Embedder, cfg: Config) -> None:
    """Единый проход по кадрам прокси: метрики качества и эмбеддинги на
    одном и том же декодированном кадре, без повторного декода.

    Пишет пачками по cfg.frame_batch_size кадров: EmbeddingStore.append
    стоит O(размера батча) (а не O(накопленного)), так что крупная пачка не
    штрафуется квадратично, а нечастый commit не топит SQLite отдельной
    транзакцией на каждый кадр.
    """
    lookup = _shot_lookup(store, media_id)
    prev_gray = None
    pending_rows: list[tuple] = []
    pending_frames: list = []
    total = 0

    # Прерывание посреди этого этапа — не крайний случай, а гарантированный
    # исход любого обрыва здесь (крышка ноутбука, нехватка места, kill -9):
    # каждый flush() коммитит только целые батчи, значит на диске всегда
    # остаётся ровно N*frame_batch_size уже вставленных строк, а
    # job_status "frames" не выставляется до самого конца. В отличие от
    # store_speech/store_transcript этот проход раньше не чистил их перед
    # повторным стартом — перезапуск дублировал уже закоммиченную часть
    # вместо продолжения. DELETE здесь и коммит этого DELETE происходят в
    # одной транзакции с первым же flush()/set_job ниже (тот же принцип,
    # что и в store_speech), поэтому недописанный прогон не оставляет
    # частично применённого удаления.
    store.conn.execute("DELETE FROM frames WHERE media_id = ?", (media_id,))

    def flush() -> None:
        if not pending_frames:
            return
        vectors = embedder.encode_images(pending_frames)
        indices = emb_store.append(vectors)
        for row, emb_idx in zip(pending_rows, indices):
            store.conn.execute(
                "INSERT INTO frames (media_id, shot_id, t_s, blur, brightness, "
                "contrast, clipped, motion, emb_idx) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (*row, emb_idx),
            )
        store.conn.commit()
        pending_rows.clear()
        pending_frames.clear()

    for frame in iter_frames(proxy, cfg.sample_fps):
        metrics, prev_gray = measure(frame.bgr, prev_gray, cfg.metric_frame_size)
        pending_rows.append((media_id, _shot_at(lookup, frame.t_s), frame.t_s,
                              metrics.blur, metrics.brightness, metrics.contrast,
                              metrics.clipped, metrics.motion))
        pending_frames.append(frame.bgr)
        total += 1
        if len(pending_frames) >= cfg.frame_batch_size:
            flush()
    flush()

    row = store.get_media(media_id)
    duration = row["duration_decoded_s"] or row["duration_probed_s"] or 0.0
    if duration > 0:
        if total == 0:
            # iter_frames на неоткрывшемся файле молча возвращает пустой
            # генератор вместо исключения (OpenCV тянет свою сборку ffmpeg,
            # отличную от системной, которой кодировался прокси —
            # расхождение кодеков между ними реальность, а не гипотеза).
            # Ноль кадров при заведомо ненулевой длительности медиа — это
            # не пустой файл, а сбой декодера; статус "done" здесь навсегда
            # вычеркнул бы контент из индекса молча.
            raise RuntimeError(
                f"iter_frames не отдал ни одного кадра для media_id={media_id} "
                f"при длительности {duration:.2f}с — вероятно, локальный "
                f"декодер (OpenCV) не смог открыть прокси"
            )
        # Частичный декод — тот же класс сбоя, только не нулевой: битый или
        # обрубленный поток отдаёт часть кадров и завершается точно так же,
        # как честный конец файла (grab() перестаёт возвращать True), без
        # исключения. Ноль кадров в этом сравнении был бы лишь частным
        # случаем total < expected, но проверяется отдельно выше — здесь
        # достаточно нулевое ожидаемое число (короткий/статичный файл) не
        # должно ложно резать total=0..tolerance кадров как сбой.
        expected = duration * cfg.sample_fps
        if total < expected - cfg.frame_count_tolerance:
            raise RuntimeError(
                f"iter_frames обработал {total} кадров для media_id={media_id}, "
                f"ожидалось ~{expected:.1f} (длительность {duration:.2f}с, "
                f"sample_fps={cfg.sample_fps}, допуск {cfg.frame_count_tolerance}) — "
                f"похоже на частичный или битый декод прокси"
            )

    store.set_job(media_id, "frames", "done")


def index_media(store: Store, media_id: int, workdir: str | Path,
                 emb_store: EmbeddingStore, embedder: Embedder, cfg: Config,
                 model_path: str | Path) -> None:
    """Провести один файл через все этапы. Выполненные этапы пропускаются.

    Порядок фиксирован: proxy -> shots -> frames -> speech -> asr. Каждый
    следующий этап зависит от данных предыдущего (shots и frames — от
    proxy_path/audio_path в media; asr — от has_speech, который выставляет
    speech), поэтому пропуск уже выполненного этапа безопасен, а вот менять
    порядок — нет.
    """
    row = store.get_media(media_id)

    if store.job_status(media_id, "proxy") != "done":
        _run_stage(store, media_id, "proxy",
                   lambda: make_proxy(store, media_id, workdir, cfg))
        row = store.get_media(media_id)
    # None, а не отсутствующий путь: cleanup.clean_proxies обнуляет
    # proxy_path/audio_path у media, чьи этапы 2-5 уже завершены — тогда
    # ветки ниже все пропущены (job_status уже "done"/"skipped"), и proxy/
    # audio нигде не разыменовываются. Голый Path(None) здесь раньше падал
    # с TypeError даже когда переиндексация файлу вообще не требовалась.
    proxy = Path(row["proxy_path"]) if row["proxy_path"] else None
    audio = Path(row["audio_path"]) if row["audio_path"] else None

    if store.job_status(media_id, "shots") != "done":
        _run_stage(store, media_id, "shots",
                   lambda: store_shots(store, media_id, proxy, cfg))

    if store.job_status(media_id, "frames") != "done":
        _run_stage(store, media_id, "frames",
                   lambda: _index_frames(store, media_id, proxy, emb_store, embedder, cfg))

    if store.job_status(media_id, "speech") != "done":
        _run_stage(store, media_id, "speech",
                   lambda: store_speech(store, media_id, audio, cfg))

    # "skipped" — это тоже финальное состояние asr (файл без речи или без
    # модели на диске), его нельзя путать с отсутствием статуса: иначе
    # каждый повторный запуск заново гонял бы has_speech-проверку впустую
    if store.job_status(media_id, "asr") not in ("done", "skipped"):
        if Path(model_path).exists():
            _run_stage(store, media_id, "asr",
                       lambda: store_transcript(store, media_id, audio, model_path, cfg))
        else:
            store.set_job(media_id, "asr", "skipped")


@dataclass(frozen=True)
class IndexSummary:
    """Итог одного прогона index_folder.

    Раньше вызывающая сторона (cli.py) печатала len(store.list_media()) —
    число найденных файлов, а не успешно обработанных, и всегда возвращала
    код 0. Прогон, где каждый файл лёг на каком-то этапе (например,
    исчерпание места на диске), рапортовал «проиндексировано файлов: N»
    с нулевым кодом возврата — успех неотличим от полного провала. total
    считается по числу файлов, отданных ingest_folder (то есть уже без
    файлов, пропущенных на самом ingest — тех, что probe() не смог
    разобрать: это не провал этапов конвейера, а файлы, которые вообще не
    являются валидным видео).
    """
    total: int
    succeeded: int
    failed: int
    failed_ids: tuple[int, ...]


def index_folder(store: Store, folder: str | Path, workdir: str | Path,
                  cfg: Config, model_path: str | Path) -> IndexSummary:
    """Обойти папку и провести каждый найденный файл через index_media.

    Ошибка одного файла (на любом этапе) пишется в jobs под синтетической
    стадией "pipeline" и не прерывает обход остальных — сточасовой архив не
    должен вставать целиком из-за одного битого файла. Конкретный этап, на
    котором файл лёг, виден отдельно: его пишет _run_stage внутри
    index_media, до того как исключение долетит сюда. Список провалившихся
    media_id возвращается в IndexSummary, чтобы вызывающая сторона могла
    отличить настоящий успех от прогона, где всё легло, но обход не упал.
    """
    media_ids = ingest_folder(store, folder, cfg)
    work = Path(workdir)
    emb_store = EmbeddingStore.open(work / "embeddings.npy", cfg.embedding_dim)
    embedder = Embedder.load(cfg, pick_device())
    failed_ids: list[int] = []
    for media_id in media_ids:
        try:
            index_media(store, media_id, work, emb_store, embedder, cfg, model_path)
        except Exception as exc:
            store.set_job(media_id, "pipeline", "error", error=repr(exc))
            failed_ids.append(media_id)
    return IndexSummary(
        total=len(media_ids),
        succeeded=len(media_ids) - len(failed_ids),
        failed=len(failed_ids),
        failed_ids=tuple(failed_ids),
    )
