"""OpenAI-compatible vision client: image/PDF encoding, disk cache, structured parsing, stats.

The same code talks to Gemini and to a local Ollama; switching is purely a `.env` change
(BASE_URL, API_KEY, MODEL_NAME, REASONING_EFFORT).

Every model response is cached on disk, keyed on everything that determines it (model, prompt,
schema, images, run_id, sampling settings). A cache hit returns the *recorded* token counts and
latency, so cost metrics reproduce exactly when the evaluation is re-run.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from dotenv import load_dotenv
from PIL import Image, ImageOps
from pydantic import BaseModel, ValidationError

from src.schema import CallStats

T = TypeVar("T", bound=BaseModel)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache"

# Image normalization: every image sent to the model is a JPEG with its longest side <= this.
MAX_SIDE_PX = 1600
JPEG_QUALITY = 90
# PDFs are rasterized at this resolution (then capped at MAX_SIDE_PX like any image).
PDF_DPI = 200
# Invoices/receipts are 1-2 pages; later pages are dropped to bound tokens and latency.
PDF_MAX_PAGES = 3

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
RAW_PREVIEW_CHARS = 2000


# ---------------------------------------------------------------- config


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    reasoning_effort: str | None = None  # sent as `reasoning_effort` only when set
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_s: float = 300

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Build from BASE_URL, API_KEY, MODEL_NAME, REASONING_EFFORT.

        `.env` in the project root is loaded first; variables already set in the process
        environment take precedence. An empty REASONING_EFFORT means "not sent".
        """
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        missing = [k for k in ("BASE_URL", "API_KEY", "MODEL_NAME") if not os.getenv(k, "").strip()]
        if missing:
            raise RuntimeError(
                f"Missing environment variable(s): {', '.join(missing)}. "
                "Copy .env.example to .env and fill it in."
            )
        effort = os.getenv("REASONING_EFFORT", "").strip() or None
        return cls(
            base_url=os.environ["BASE_URL"].strip(),
            api_key=os.environ["API_KEY"].strip(),
            model=os.environ["MODEL_NAME"].strip(),
            reasoning_effort=effort,
        )


class ExtractionError(Exception):
    """The model output could not be parsed into the schema.

    `raw_text` is the full model output, `finish_reason` the API's finish reason (if known), and
    `stats` the cost of the failed call, so callers can still account for it.
    """

    def __init__(
        self,
        message: str,
        raw_text: str = "",
        finish_reason: str | None = None,
        stats: CallStats | None = None,
    ):
        super().__init__(message)
        self.raw_text = raw_text
        self.finish_reason = finish_reason
        self.stats = stats or CallStats()


# ---------------------------------------------------------------- images


def _normalize_image(img: Image.Image) -> bytes:
    """Apply EXIF orientation, flatten to RGB, cap the longest side, encode as JPEG."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        img = Image.new("RGB", rgba.size, (255, 255, 255))
        img.paste(rgba, mask=rgba.getchannel("A"))
    elif img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def _pdf_to_images(data: bytes) -> list[bytes]:
    import pymupdf

    out = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc.pages(0, min(doc.page_count, PDF_MAX_PAGES)):
            pix = page.get_pixmap(dpi=PDF_DPI)
            out.append(_normalize_image(Image.open(io.BytesIO(pix.tobytes("png")))))
    if not out:
        raise ValueError("PDF has no pages")
    return out


def _is_pdf(data: bytes, filename: str) -> bool:
    return data[:1024].lstrip().startswith(b"%PDF") or Path(filename).suffix.lower() == ".pdf"


def images_from_bytes(data: bytes, filename: str = "") -> list[bytes]:
    """Turn an uploaded file into model-ready JPEGs (one per page).

    PDFs (by magic bytes or `.pdf` extension) are rasterized, first PDF_MAX_PAGES pages only.
    Anything else is opened with Pillow (JPEG/PNG/WebP); unreadable input raises ValueError.
    """
    if not data:
        raise ValueError(f"Empty file: {filename or '<upload>'}")
    if _is_pdf(data, filename):
        return _pdf_to_images(data)
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            return [_normalize_image(img)]
    except Exception as e:  # Pillow raises several types for bad input
        raise ValueError(f"Unsupported or unreadable image: {filename or '<upload>'} ({e})") from e


def load_images(path: str | Path) -> list[bytes]:
    """Load an image or PDF from disk as a list of model-ready JPEGs."""
    path = Path(path)
    return images_from_bytes(path.read_bytes(), path.name)


# ---------------------------------------------------------------- parsing

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_json_text(text: str) -> str:
    """Strip reasoning blocks, ``` fences and surrounding prose; return the outermost {...}."""
    text = _THINK_BLOCK.sub("", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object found")
    return text[start : end + 1]


def parse_response(text: str, schema: type[T]) -> T:
    """Parse model text into `schema`, raising ExtractionError with the raw text on failure."""
    preview = text if len(text) <= RAW_PREVIEW_CHARS else text[:RAW_PREVIEW_CHARS] + "…[truncated]"
    try:
        return schema.model_validate_json(extract_json_text(text))
    except (ValueError, ValidationError) as e:  # ValidationError subclasses ValueError
        raise ExtractionError(
            f"Could not parse model output into {schema.__name__}: {e}\nRaw output: {preview}",
            raw_text=text,
        ) from e


# ---------------------------------------------------------------- client


def strict_schema(schema: dict) -> dict:
    """Return a deep copy of a JSON schema with every object property marked required.

    Pydantic leaves fields with defaults out of "required"; under constrained decoding (Ollama)
    the model may then stop after a few fields. Nullable fields stay nullable via their own
    anyOf/null type, so "required" only forces the key to be emitted.
    """

    def walk(node):
        if isinstance(node, dict):
            out = {k: walk(v) for k, v in node.items()}
            if isinstance(out.get("properties"), dict):
                out["required"] = list(out["properties"])
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LLMClient:
    def __init__(
        self,
        config: LLMConfig,
        cache_dir: Path | None = DEFAULT_CACHE_DIR,
        client: Any = None,
    ):
        """`client` is any object with `.chat.completions.create(...)` (injectable for tests);
        by default an `openai.OpenAI` client is built from `config`. `cache_dir=None` disables
        caching."""
        self.config = config
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=config.base_url, api_key=config.api_key, timeout=config.timeout_s
            )
        self._client = client
        self.last_cache_hit = False  # True if the most recent extract() was served from cache

    # -- cache

    def cache_key(self, prompt: str, images: list[bytes], schema: type[BaseModel], run_id: int) -> str:
        c = self.config
        payload = {
            "model": c.model,
            "prompt": prompt,
            "schema": strict_schema(schema.model_json_schema()),
            "images": [_sha256(img) for img in images],
            "run_id": run_id,
            "temperature": c.temperature,
            "reasoning_effort": c.reasoning_effort,
            # Output can be truncated by max_tokens, so it determines the response too.
            "max_tokens": c.max_tokens,
        }
        return _sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode())

    def _cache_path(self, key: str) -> Path | None:
        return self.cache_dir / key[:2] / f"{key}.json" if self.cache_dir else None

    def _cache_read(self, key: str) -> dict | None:
        path = self._cache_path(key)
        if path is None or not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None  # corrupt entry: treat as a miss and overwrite

    def _cache_write(self, key: str, entry: dict) -> None:
        path = self._cache_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)  # atomic, so a crash never leaves a half-written entry

    # -- request

    def build_request(self, prompt: str, images: list[bytes], schema: type[BaseModel]) -> dict:
        c = self.config
        content: list[dict] = [{"type": "text", "text": prompt}]
        for img in images:
            b64 = base64.b64encode(img).decode("ascii")
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            )
        request = {
            "model": c.model,
            "messages": [{"role": "user", "content": content}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": strict_schema(schema.model_json_schema()),
                },
            },
            "temperature": c.temperature,
            "max_tokens": c.max_tokens,
        }
        if c.reasoning_effort:
            request["reasoning_effort"] = c.reasoning_effort
        return request

    def extract(
        self, prompt: str, images: list[bytes], schema: type[T], run_id: int = 0
    ) -> tuple[T, CallStats]:
        """One model call (or cache hit) → parsed `schema` instance and its cost.

        Raises ExtractionError (with `.stats` filled in) when the output cannot be parsed.
        """
        key = self.cache_key(prompt, images, schema, run_id)
        entry = self._cache_read(key)
        self.last_cache_hit = entry is not None
        if entry is None:
            entry = self._call(prompt, images, schema)
            # Empty output is not cached: it usually means a config problem (token budget,
            # thinking mode) that should be retried once fixed, not a reproducible answer.
            if entry["content"].strip():
                self._cache_write(key, entry)

        stats = CallStats(
            calls=1,
            prompt_tokens=entry.get("prompt_tokens", 0),
            completion_tokens=entry.get("completion_tokens", 0),
            latency_s=entry.get("latency_s", 0.0),
        )
        content = entry["content"]
        finish_reason = entry.get("finish_reason")
        if not content.strip():
            raise ExtractionError(
                f"Model returned empty content (finish_reason={finish_reason!r}). A thinking "
                "model may have spent its whole budget reasoning: raise max_tokens or lower "
                "reasoning_effort.",
                raw_text=content,
                finish_reason=finish_reason,
                stats=stats,
            )
        try:
            return parse_response(content, schema), stats
        except ExtractionError as e:
            e.finish_reason, e.stats = finish_reason, stats
            raise

    def _call(self, prompt: str, images: list[bytes], schema: type[BaseModel]) -> dict:
        request = self.build_request(prompt, images, schema)
        t0 = time.perf_counter()
        response = self._client.chat.completions.create(**request)
        latency = time.perf_counter() - t0

        choice = response.choices[0] if response.choices else None
        content = (choice.message.content if choice and choice.message else None) or ""
        usage = getattr(response, "usage", None)
        return {
            "content": content,
            "finish_reason": getattr(choice, "finish_reason", None),
            "prompt_tokens": (getattr(usage, "prompt_tokens", None) or 0) if usage else 0,
            "completion_tokens": (getattr(usage, "completion_tokens", None) or 0) if usage else 0,
            "latency_s": round(latency, 3),
            "model": getattr(response, "model", None) or self.config.model,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
