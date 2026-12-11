"""Обновление векторного индекса Qdrant из data/dataset.json."""

import argparse
import sys
from contextlib import closing
from itertools import batched
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from config import ConfigError, SearchSettings
from etl_airtable import DatasetRecord, ETLError, load_dataset, normalize_difficulty
from rag_engine import (
    APIEmbedder,
    EMBEDDING_FIELD,
    Embedder,
    SearchError,
    collection_size,
    label_key,
    open_qdrant,
    search_text,
    validate_vectors,
)

BATCH_SIZE = 32


def point_id(record_id: str) -> str:
    # Qdrant принимает UUID или целые числа. UUID для одной записи всегда одинаков.
    return str(uuid5(NAMESPACE_URL, f"urn:airtable:{record_id}"))


def point_payload(task: DatasetRecord, embedder: Embedder) -> dict:
    return {
        EMBEDDING_FIELD: embedder.identity,
        "topic_keys": sorted({label_key(value) for value in task.topic_values}),
        "subtopic_keys": sorted({label_key(value) for value in task.subtopic_values}),
        "difficulty_keys": sorted({
            label_key(normalize_difficulty(value)) for value in task.difficulty_values
        }),
        "task": task.model_dump(mode="json"),
    }


def existing_points(
    client: QdrantClient, collection: str, embedder: Embedder
) -> dict[models.ExtendedPointId, dict]:
    points = {}
    offset = None
    while True:
        page, offset = client.scroll(
            collection, limit=256, offset=offset, with_payload=True, with_vectors=False
        )
        for point in page:
            payload = point.payload or {}
            task = payload.get("task")
            if (
                payload.get(EMBEDDING_FIELD) != embedder.identity
                or not isinstance(task, dict)
                or not isinstance(task.get("id"), str)
                or point_id(task["id"]) != point.id
            ):
                raise SearchError(
                    "Коллекция содержит данные другой модели или проекта. "
                    "Укажите новое имя в QDRANT_COLLECTION."
                )
            points[point.id] = payload
        if offset is None:
            return points


def index_dataset(
    client: QdrantClient,
    collection: str,
    embedder: Embedder,
    tasks: dict[str, DatasetRecord],
) -> tuple[int, int, int]:
    """Вернуть количество обновлённых, удалённых и неизменившихся записей."""
    exists = client.collection_exists(collection)
    size = collection_size(client, collection) if exists else None
    current = existing_points(client, collection, embedder) if exists else {}
    desired = {point_id(task.id): point_payload(task, embedder) for task in tasks.values()}
    changed = [(pid, payload) for pid, payload in desired.items() if current.get(pid) != payload]

    for batch in batched(changed, BATCH_SIZE):
        texts = [search_text(tasks[payload["task"]["id"]]) for _, payload in batch]
        vectors = embedder.embed(texts)
        size = validate_vectors(vectors, len(batch), size)
        if not exists:
            client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
            )
            exists = True
        client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(id=pid, payload=payload, vector=vector)
                for (pid, payload), vector in zip(batch, vectors, strict=True)
            ],
            wait=True,
        )

    # После успешной записи удаляем эталоны, отсутствующие в текущем датасете.
    obsolete = current.keys() - desired.keys()
    for batch in batched(obsolete, BATCH_SIZE):
        client.delete(
            collection_name=collection, points_selector=models.PointIdsList(points=list(batch)), wait=True
        )
    return len(changed), len(obsolete), len(desired) - len(changed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Путь к JSON, полученному из ETL.")
    args = parser.parse_args()
    try:
        settings = SearchSettings.from_env()
        path = args.dataset or settings.data_dir / "dataset.json"
        if not path.is_file():
            raise SearchError(f"Файл {path} отсутствует. Сначала запустите etl_airtable.py.")
        tasks = load_dataset(path)
        with httpx.Client(timeout=settings.timeout) as http, closing(open_qdrant(settings)) as qdrant:
            updated, removed, unchanged = index_dataset(
                qdrant, settings.collection, APIEmbedder(settings, http), tasks
            )
        print(f"В датасете: {len(tasks)}. Обновлено: {updated}. Удалено: {removed}. Без изменений: {unchanged}.")
        return 0
    except ApiException as exc:
        print(f"Ошибка Qdrant. Проверьте URL, доступ и версию сервера (HTTP {getattr(exc, 'status_code', '—')}).",
              file=sys.stderr)
    except (ConfigError, SearchError, ETLError, OSError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
