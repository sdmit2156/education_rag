"""Параметры ETL из переменных окружения и файла .env рядом с кодом."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent


class ConfigError(ValueError):
    """Настройки отсутствуют или имеют недопустимое значение."""


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigError(f"Заполните {name} в .env или в окружении.")
    return value


def project_path(value: str) -> Path:
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def api_url(name: str, default: str) -> str:
    base_url = os.getenv(name, default).strip().rstrip("/")
    try:
        parsed = urlsplit(base_url)
        valid = (
            parsed.scheme in {"https", "http"}
            and parsed.hostname
            and not any((parsed.query, parsed.fragment, parsed.username, parsed.password))
        )
    except ValueError:
        valid = False
    if not valid:
        raise ConfigError(f"{name} должен содержать базовый HTTP(S)-адрес API.")
    return base_url


def number(name: str, default: int | float, minimum: int | float, maximum: int | float):
    raw = os.getenv(name, str(default))
    try:
        parsed = type(default)(raw)
    except ValueError:
        raise ConfigError(f"{name} должно быть числом типа {type(default).__name__}.") from None
    if not minimum <= parsed <= maximum:
        raise ConfigError(f"{name} должно быть в диапазоне {minimum}–{maximum}.")
    return parsed


def flag(name: str, default: str) -> bool:
    value = os.getenv(name, default).strip().lower()
    if value in {"true", "1", "yes"}:
        return True
    if value in {"false", "0", "no"}:
        return False
    raise ConfigError(f"Для {name} укажите true или false.")


@dataclass(frozen=True)
class Settings:
    airtable_token: str = field(repr=False)
    base_id: str
    table_name: str
    vlm_api_key: str = field(repr=False)
    vlm_base_url: str
    vlm_model: str
    vlm_json_mode: bool
    vlm_delay: float
    data_dir: Path
    link_map_path: Path | None
    timeout: float
    attempts: int
    max_image_bytes: int

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        mapping_path = os.getenv("AIRTABLE_LINK_MAP_PATH", "").strip()
        return cls(
            airtable_token=required("AIRTABLE_TOKEN"),
            base_id=required("BASE_ID"),
            table_name=required("TABLE_NAME"),
            vlm_api_key=required("VLM_API_KEY"),
            vlm_base_url=api_url("VLM_BASE_URL", "https://api.openai.com/v1"),
            vlm_model=os.getenv("VLM_MODEL", "gpt-4.1-mini").strip() or "gpt-4.1-mini",
            vlm_json_mode=flag("VLM_JSON_MODE", "true"),
            vlm_delay=number("VLM_REQUEST_DELAY_SECONDS", 0.5, 0, 60),
            data_dir=project_path(os.getenv("DATA_DIR", "").strip() or "data"),
            link_map_path=project_path(mapping_path) if mapping_path else None,
            timeout=number("HTTP_TIMEOUT_SECONDS", 60.0, 1, 600),
            attempts=number("HTTP_ATTEMPTS", 4, 1, 10),
            max_image_bytes=number("MAX_IMAGE_MB", 10, 1, 50) * 1024**2,
        )


@dataclass(frozen=True)
class SearchSettings:
    data_dir: Path
    qdrant_path: Path
    qdrant_url: str | None
    qdrant_api_key: str | None = field(repr=False)
    collection: str
    embedding_key: str = field(repr=False)
    embedding_url: str
    embedding_model: str
    timeout: float
    attempts: int

    @classmethod
    def from_env(cls) -> "SearchSettings":
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        data_dir = project_path(os.getenv("DATA_DIR", "").strip() or "data")
        qdrant_path = os.getenv("QDRANT_PATH", "").strip()
        qdrant_url = api_url("QDRANT_URL", "") if os.getenv("QDRANT_URL", "").strip() else None
        return cls(
            data_dir=data_dir,
            qdrant_path=project_path(qdrant_path) if qdrant_path else data_dir / "qdrant",
            qdrant_url=qdrant_url,
            qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip() or None,
            collection=os.getenv("QDRANT_COLLECTION", "").strip() or "ce_ct_tasks",
            embedding_key=required("EMBEDDING_API_KEY"),
            embedding_url=api_url("EMBEDDING_BASE_URL", "https://api.openai.com/v1"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or "text-embedding-3-small",
            timeout=number("HTTP_TIMEOUT_SECONDS", 60.0, 1, 600),
            attempts=number("HTTP_ATTEMPTS", 4, 1, 10),
        )


@dataclass(frozen=True)
class GenerationSettings:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    json_mode: bool
    timeout: float
    attempts: int

    @classmethod
    def from_env(cls) -> "GenerationSettings":
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        return cls(
            api_key=required("LLM_API_KEY"),
            base_url=api_url("LLM_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("LLM_MODEL", "").strip() or "gpt-4.1-mini",
            json_mode=flag("LLM_JSON_MODE", "true"),
            timeout=number("HTTP_TIMEOUT_SECONDS", 60.0, 1, 600),
            attempts=number("HTTP_ATTEMPTS", 4, 1, 10),
        )
