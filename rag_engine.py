"""Поиск эталонов в Qdrant для дальнейшей генерации заданий."""

import argparse
import hashlib
import json
import math
import sys
from contextlib import closing
from dataclasses import dataclass
from typing import Protocol

import httpx
from pydantic import ValidationError
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from config import ConfigError, SearchSettings
from etl_airtable import DatasetRecord, ETLError, normalize_difficulty, send_json

EMBEDDING_FIELD = "embedding_id"


class SearchError(RuntimeError):
    """Ошибка конфигурации или содержимого поискового индекса."""


class Embedder(Protocol):
    @property
    def identity(self) -> str: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class APIEmbedder:
    """Клиент OpenAI-совместимого эндпоинта /embeddings."""

    def __init__(self, settings: SearchSettings, client: httpx.Client):
        self.settings = settings
        self.client = client
        source = f"{settings.embedding_url}\n{settings.embedding_model}"
        self.identity = hashlib.sha256(source.encode("utf-8")).hexdigest()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        settings = self.settings
        data = send_json(
            self.client, "API эмбеддингов", settings.attempts, "POST",
            f"{settings.embedding_url}/embeddings",
            headers={"Authorization": f"Bearer {settings.embedding_key}"},
            json={"model": settings.embedding_model, "input": texts},
        )
        try:
            items = data["data"]
            if not isinstance(items, list) or len(items) != len(texts):
                raise ValueError
            # Соблюдаем порядок входа даже если API вернул элементы в другом порядке.
            positions = [item["index"] for item in items]
            if any(type(index) is not int for index in positions):
                raise ValueError
            if sorted(positions) != list(range(len(texts))):
                raise ValueError
            vectors = [item["embedding"] for item in sorted(items, key=lambda item: item["index"])]
            validate_vectors(vectors, len(texts))
            return vectors
        except (KeyError, TypeError, ValueError, SearchError):
            raise SearchError("API эмбеддингов вернул некорректные векторы или их индексы.") from None


def validate_vectors(vectors: list[list[float]], count: int, size: int | None = None) -> int:
    if len(vectors) != count or not vectors or not isinstance(vectors[0], list):
        raise SearchError("Получено неверное количество векторов.")
    size = len(vectors[0]) if size is None else size
    for vector in vectors:
        if (
            not isinstance(vector, list)
            or not size
            or len(vector) != size
            or any(type(value) not in {int, float} or not math.isfinite(value) for value in vector)
            or not any(vector)
        ):
            raise SearchError("Получен пустой, некорректный или несовместимый по размеру вектор.")
    return size


def open_qdrant(settings: SearchSettings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=settings.timeout,
        )
    return QdrantClient(path=str(settings.qdrant_path))


def collection_size(client: QdrantClient, collection: str) -> int:
    vectors = client.get_collection(collection).config.params.vectors
    if not isinstance(vectors, models.VectorParams) or vectors.distance != models.Distance.COSINE:
        raise SearchError("Коллекция должна использовать один вектор с косинусной метрикой.")
    return vectors.size


def label_key(label: str) -> str:
    return " ".join(label.casefold().replace("ё", "е").split())


def search_text(task: DatasetRecord) -> str:
    rows = [
        ("Тема", task.topic),
        ("Подтема", task.subtopic),
        ("Сложность", task.difficulty),
        ("Условие", task.condition_latex),
        ("Варианты", " | ".join(task.choices_latex)),
        ("Чертёж", task.diagram_description),
    ]
    return "\n".join(f"{title}: {value}" for title, value in rows if value)


def keyword(field: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


def filter_levels(
    topic: str | None, subtopic: str | None, difficulty: str | None
) -> list[tuple[str, dict[str, str]]]:
    keys = {
        "topic_keys": label_key(topic or ""),
        "subtopic_keys": label_key(subtopic or ""),
        "difficulty_keys": label_key(normalize_difficulty(difficulty or "")),
    }
    candidates = [
        ("exact", tuple(field for field, value in keys.items() if value)),
        ("subtopic_and_difficulty", ("subtopic_keys", "difficulty_keys")),
        ("topic_and_difficulty", ("topic_keys", "difficulty_keys")),
        ("subtopic", ("subtopic_keys",)),
        ("topic", ("topic_keys",)),
        ("difficulty", ("difficulty_keys",)),
        ("semantic", ()),
    ]
    result = []
    seen = set()
    for stage, fields in candidates:
        signature = frozenset(fields)
        if stage == "exact" and not fields:
            continue
        if signature not in seen and all(keys[field] for field in fields):
            result.append((stage, {field: keys[field] for field in fields}))
            seen.add(signature)
    return result


@dataclass(frozen=True)
class SearchHit:
    task: DatasetRecord
    score: float
    stage: str


class RagEngine:
    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder):
        self.client = client
        self.collection = collection
        self.embedder = embedder

    def search_tasks(
        self,
        query: str,
        *,
        topic: str | None = None,
        subtopic: str | None = None,
        difficulty: str | None = None,
        limit: int = 5,
        require_topic: bool = False,
    ) -> list[SearchHit]:
        if not query.strip() or limit < 1:
            raise SearchError("Укажите непустой запрос и положительное количество результатов.")
        if not self.client.collection_exists(self.collection):
            raise SearchError(f"Коллекция {self.collection!r} отсутствует. Сначала запустите indexer.py.")

        embedding_filter = keyword(EMBEDDING_FIELD, self.embedder.identity)
        size = collection_size(self.client, self.collection)
        total = self.client.count(self.collection, exact=True).count
        if total == 0:
            return []
        compatible = self.client.count(
            self.collection, count_filter=models.Filter(must=[embedding_filter]), exact=True
        ).count
        if compatible != total:
            raise SearchError("Индекс создан другой моделью эмбеддингов или в несовместимом формате.")

        levels = filter_levels(topic, subtopic, difficulty)
        if require_topic:
            if not (topic or subtopic):
                return []
            required = {key for key, value in (("topic_keys", topic), ("subtopic_keys", subtopic)) if value}
            if difficulty:
                required.add("difficulty_keys")
            levels = [(stage, filters) for stage, filters in levels if required <= filters.keys()]
            if bool(topic) != bool(subtopic):
                # A single label may be parsed as either a topic or a subtopic.
                key = "topic_keys" if topic else "subtopic_keys"
                other = "subtopic_keys" if topic else "topic_keys"
                levels += [(stage, {other if k == key else k: v for k, v in filters.items()})
                           for stage, filters in levels]
            scopes = [models.Filter(must=[keyword(k, v) for k, v in filters.items()])
                      for _, filters in levels]
            if not self.client.count(collection_name=self.collection,
                                     count_filter=models.Filter(should=scopes), exact=True).count:
                return []
        vectors = self.embedder.embed([query.strip()])
        validate_vectors(vectors, 1, size)
        hits: list[SearchHit] = []
        selected: set[models.ExtendedPointId] = set()
        for stage, filters in levels:
            if len(hits) >= limit:
                break
            must = [embedding_filter, *(keyword(field, value) for field, value in filters.items())]
            exclusion = [models.HasIdCondition(has_id=list(selected))] if selected else None
            response = self.client.query_points(
                collection_name=self.collection,
                query=vectors[0],
                query_filter=models.Filter(must=must, must_not=exclusion),
                limit=limit - len(hits),
                with_payload=["task"],
            )
            for point in response.points:
                try:
                    task = DatasetRecord.model_validate((point.payload or {}).get("task"))
                except ValidationError:
                    raise SearchError("В индексе найдена запись без корректного задания. Запустите indexer.py.") from None
                hits.append(SearchHit(task, point.score, stage))
                selected.add(point.id)
        return hits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Текст поискового запроса.")
    parser.add_argument("--topic", help="Фильтр по глобальной теме.")
    parser.add_argument("--subtopic", help="Фильтр по подтеме.")
    parser.add_argument("--difficulty", help="Фильтр по сложности.")
    parser.add_argument("--limit", type=int, default=5, help="Сколько эталонов вернуть.")
    args = parser.parse_args()
    try:
        settings = SearchSettings.from_env()
        with httpx.Client(timeout=settings.timeout) as http, closing(open_qdrant(settings)) as qdrant:
            engine = RagEngine(qdrant, settings.collection, APIEmbedder(settings, http))
            hits = engine.search_tasks(
                args.query, topic=args.topic, subtopic=args.subtopic,
                difficulty=args.difficulty, limit=args.limit,
            )
        print(json.dumps([
            {
                "match_stage": hit.stage,
                "score": hit.score,
                "task": hit.task.model_dump(mode="json"),
            }
            for hit in hits
        ], ensure_ascii=False, indent=2))
        return 0
    except ApiException as exc:
        print(f"Ошибка Qdrant. Проверьте URL, доступ и версию сервера (HTTP {getattr(exc, 'status_code', '—')}).",
              file=sys.stderr)
    except (ConfigError, SearchError, ETLError, OSError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
