"""Shared FastAPI dependencies and helpers for src/api.py and the routers in src/routers/.

Kept apart from api.py so a router module can import them without importing the app (which
includes the routers). Tests override `get_extractor` and `get_store` through
`app.dependency_overrides`; api.py re-exports both, so `api.get_store` is the same object.
"""

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends

from src.agent import Extractor
from src.llm import PROJECT_ROOT, LLMClient, LLMConfig
from src.records import RecordStore


def env_path(name: str, default: str) -> Path | None:
    value = os.getenv(name, default).strip()
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def review_threshold() -> float:
    return float(os.getenv("REVIEW_THRESHOLD", "0.8"))


@lru_cache(maxsize=1)
def get_extractor() -> Extractor:
    """The model client, built once from the environment (overridden in tests)."""
    return LLMClient(
        LLMConfig.from_env(), cache_dir=env_path("API_CACHE_DIR", "data/records/cache")
    )


@lru_cache(maxsize=1)
def get_store() -> RecordStore:
    """The records sink (overridden in tests)."""
    return RecordStore(env_path("RECORDS_DB", "data/records/records.db"))


ExtractorDep = Annotated[Extractor, Depends(get_extractor)]
StoreDep = Annotated[RecordStore, Depends(get_store)]


def json_or_none(value: Any) -> Any:
    """Dify's Custom Tool form sends object parameters as JSON text and unset ones as "":
    accept both alongside real JSON objects."""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text[0] in "{[":
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return value  # let field validation report it
    return value


def one_payload(body: Any) -> Any:
    """Model validator for a body that takes an extraction result or a bare invoice record."""
    if (body.result is None) == (body.record is None):
        raise ValueError("Send exactly one of `result` or `record`")
    return body
