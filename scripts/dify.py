"""What the scripts that drive Dify share: its Service API, a temporary API key, its database, and
where our own records API and database are.

Environment: DIFY_API (http://localhost/v1), RECORDS_API (http://localhost:8000), RECORDS_DB
(data/records/records.db).
"""

import json
import os
import secrets
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
DB_CONTAINER = "docker-db_postgres-1"


def api_url() -> str:
    return os.getenv("DIFY_API", "http://localhost/v1")


def client(key: str, timeout: float) -> httpx.Client:
    """Dify's Service API for the app that `key` belongs to."""
    return httpx.Client(base_url=api_url(), headers={"Authorization": f"Bearer {key}"},
                        timeout=httpx.Timeout(timeout, connect=10))  # fmt: skip


def events(response: httpx.Response) -> Iterator[dict[str, Any]]:
    """The JSON events of a streaming response; keep-alive lines are skipped."""
    for line in response.iter_lines():
        if line.startswith("data:"):
            text = line[5:].strip()
            if text:
                try:
                    yield json.loads(text)
                except json.JSONDecodeError:
                    continue


def psql(sql: str) -> str:
    out = subprocess.run(
        ["docker", "exec", DB_CONTAINER, "psql", "-U", "postgres", "-d", "dify", "-At", "-c", sql],
        capture_output=True, text=True, check=True)  # fmt: skip
    return out.stdout.strip()


def _create_key(app_name: str) -> tuple[str, str]:
    """(id, token) of a new Service API key for the app, inserted the way Dify stores its keys."""
    row = psql(f"select id, tenant_id from apps where name = '{app_name}' "
               "order by created_at desc limit 1;")  # fmt: skip
    if not row:
        raise SystemExit(f"No Dify app named {app_name!r}")
    app_id, tenant_id = row.split("|")
    token = "app-" + secrets.token_urlsafe(18)
    key_id = psql(f"insert into api_tokens (app_id, tenant_id, type, token) values "
                  f"('{app_id}', '{tenant_id}', 'app', '{token}') returning id;").splitlines()[0]
    return key_id, token


@contextmanager
def service_key(env_name: str, app_name: str) -> Iterator[str]:
    """The key in the environment variable if it is set, else a temporary key for the app that is
    always deleted afterwards."""
    if key := os.getenv(env_name):
        yield key
        return
    key_id, token = _create_key(app_name)
    try:
        yield token
    finally:
        psql(f"delete from api_tokens where id = '{key_id}';")


def records_api() -> httpx.Client:
    return httpx.Client(base_url=os.getenv("RECORDS_API", "http://localhost:8000"), timeout=30)


def records_db() -> Path:
    p = Path(os.getenv("RECORDS_DB", "data/records/records.db"))
    return p if p.is_absolute() else ROOT / p
