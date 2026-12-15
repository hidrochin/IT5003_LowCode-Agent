import base64
import io
import json
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image

from src import llm
from src.llm import (
    MAX_SIDE_PX,
    PDF_MAX_PAGES,
    ExtractionError,
    LLMClient,
    LLMConfig,
    images_from_bytes,
    load_images,
    strict_schema,
)
from src.schema import CallStats, InvoiceData

GOOD_JSON = json.dumps(
    {
        "vendor_name": "Quán Phở Hà Nội",
        "invoice_number": None,
        "invoice_date": "2026-12-15",
        "line_items": [{"description": "Phở bò", "quantity": 2, "unit_price": 50000, "amount": 100000}],
        "subtotal": 100000,
        "discount_amount": None,
        "service_charge": 0,
        "tax_amount": 8000,
        "total_amount": 108000,
    },
    ensure_ascii=False,
)


class FakeClient:
    """Mimics `openai.OpenAI().chat.completions.create` and records every request."""

    def __init__(self, contents, prompt_tokens=1200, completion_tokens=300, finish_reason="stop", usage=True):
        self.contents = list(contents) if isinstance(contents, list) else [contents]
        self.requests = []
        self.prompt_tokens, self.completion_tokens = prompt_tokens, completion_tokens
        self.finish_reason, self.usage = finish_reason, usage
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        content = self.contents[min(len(self.requests), len(self.contents)) - 1]
        usage = (
            SimpleNamespace(prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens)
            if self.usage
            else None
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content), finish_reason=self.finish_reason
                )
            ],
            usage=usage,
            model=kwargs["model"],
        )


def _config(**kw) -> LLMConfig:
    return LLMConfig(base_url="http://x/v1", api_key="k", model="m", **kw)


IMG = [b"\xff\xd8fake-jpeg-1", b"\xff\xd8fake-jpeg-2"]


# ---------------------------------------------------------------- request shape


def test_request_shape(tmp_path):
    fake = FakeClient(GOOD_JSON)
    client = LLMClient(_config(), cache_dir=tmp_path, client=fake)
    data, stats = client.extract("PROMPT", IMG, InvoiceData)

    assert isinstance(data, InvoiceData) and data.total_amount == 108000
    assert data.discount_amount == 0  # null -> 0 via schema validator
    req = fake.requests[0]
    assert req["model"] == "m"
    assert req["temperature"] == 0.0 and req["max_tokens"] == 4096
    assert "reasoning_effort" not in req
    (msg,) = req["messages"]
    assert msg["role"] == "user"
    parts = msg["content"]
    assert parts[0] == {"type": "text", "text": "PROMPT"}
    assert len(parts) == 3
    for part, img in zip(parts[1:], IMG):
        assert part["type"] == "image_url"
        url = part["image_url"]["url"]
        assert url.startswith("data:image/jpeg;base64,")
        assert base64.b64decode(url.split(",", 1)[1]) == img
    rf = req["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "InvoiceData"
    assert rf["json_schema"]["schema"] == strict_schema(InvoiceData.model_json_schema())

    assert stats.calls == 1 and stats.prompt_tokens == 1200 and stats.completion_tokens == 300
    assert stats.latency_s >= 0


def test_strict_schema_requires_every_property():
    raw = InvoiceData.model_json_schema()
    raw_before = json.dumps(raw, sort_keys=True)
    strict = strict_schema(raw)

    assert strict["required"] == list(strict["properties"])
    assert set(strict["required"]) == set(InvoiceData.model_fields)
    line_item = strict["$defs"]["LineItem"]
    assert line_item["required"] == list(line_item["properties"])
    assert set(line_item["required"]) == {"description", "quantity", "unit_price", "amount"}
    # nullable fields stay nullable
    assert {"type": "null"} in strict["properties"]["invoice_number"]["anyOf"]
    # Pydantic's cached schema is not mutated
    assert json.dumps(raw, sort_keys=True) == raw_before
    assert "vendor_name" not in InvoiceData.model_json_schema().get("required", [])


def test_reasoning_effort_sent_when_set(tmp_path):
    fake = FakeClient(GOOD_JSON)
    LLMClient(_config(reasoning_effort="low"), cache_dir=None, client=fake).extract("P", IMG, InvoiceData)
    assert fake.requests[0]["reasoning_effort"] == "low"


def test_missing_usage_gives_zero_tokens():
    fake = FakeClient(GOOD_JSON, usage=False)
    _, stats = LLMClient(_config(), cache_dir=None, client=fake).extract("P", IMG, InvoiceData)
    assert stats == CallStats(calls=1, prompt_tokens=0, completion_tokens=0, latency_s=stats.latency_s)


# ---------------------------------------------------------------- cache


def test_cache_miss_writes_then_hit_skips_call(tmp_path):
    fake = FakeClient(GOOD_JSON)
    client = LLMClient(_config(), cache_dir=tmp_path, client=fake)
    data1, stats1 = client.extract("P", IMG, InvoiceData)
    assert client.last_cache_hit is False
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1
    key = client.cache_key("P", IMG, InvoiceData, 0)
    assert files[0] == tmp_path / key[:2] / f"{key}.json"
    entry = json.loads(files[0].read_text(encoding="utf-8"))
    assert set(entry) >= {"content", "prompt_tokens", "completion_tokens", "latency_s", "model", "created"}

    # make the recorded stats distinctive, then confirm a hit returns them verbatim
    entry["latency_s"] = 12.5
    files[0].write_text(json.dumps(entry), encoding="utf-8")
    client2 = LLMClient(_config(), cache_dir=tmp_path, client=fake)
    data2, stats2 = client2.extract("P", IMG, InvoiceData)
    assert len(fake.requests) == 1  # no new call
    assert client2.last_cache_hit is True
    assert data2 == data1
    assert stats2 == CallStats(calls=1, prompt_tokens=1200, completion_tokens=300, latency_s=12.5)


def test_cache_key_depends_on_inputs(tmp_path):
    c = LLMClient(_config(), cache_dir=tmp_path, client=FakeClient(GOOD_JSON))
    base = c.cache_key("P", IMG, InvoiceData, 0)
    assert c.cache_key("P", IMG, InvoiceData, 0) == base
    assert c.cache_key("P", IMG, InvoiceData, 1) != base
    assert c.cache_key("P2", IMG, InvoiceData, 0) != base
    assert c.cache_key("P", IMG[:1], InvoiceData, 0) != base
    assert c.cache_key("P", IMG, CallStats, 0) != base
    for cfg in (_config(reasoning_effort="low"), _config(temperature=0.5)):
        other = LLMClient(cfg, cache_dir=tmp_path, client=FakeClient(GOOD_JSON))
        assert other.cache_key("P", IMG, InvoiceData, 0) != base


def test_run_id_changes_cache_entry(tmp_path):
    fake = FakeClient(GOOD_JSON)
    client = LLMClient(_config(), cache_dir=tmp_path, client=fake)
    client.extract("P", IMG, InvoiceData, run_id=0)
    client.extract("P", IMG, InvoiceData, run_id=1)
    client.extract("P", IMG, InvoiceData, run_id=0)
    assert len(fake.requests) == 2
    assert len(list(tmp_path.rglob("*.json"))) == 2


def test_cache_disabled(tmp_path):
    fake = FakeClient(GOOD_JSON)
    client = LLMClient(_config(), cache_dir=None, client=fake)
    client.extract("P", IMG, InvoiceData)
    client.extract("P", IMG, InvoiceData)
    assert len(fake.requests) == 2


# ---------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    "content",
    [
        f"```json\n{GOOD_JSON}\n```",
        f"```\n{GOOD_JSON}\n```",
        f"Here is the extracted data:\n\n{GOOD_JSON}\n\nLet me know if you need anything else.",
        f"<think>The total is {{maybe}} 108000.</think>\n{GOOD_JSON}",
    ],
)
def test_fence_and_prose_stripping(content):
    data, _ = LLMClient(_config(), cache_dir=None, client=FakeClient(content)).extract("P", IMG, InvoiceData)
    assert data.vendor_name == "Quán Phở Hà Nội" and data.total_amount == 108000


def test_bad_json_raises_and_is_cached(tmp_path):
    fake = FakeClient('{"total_amount": "lots", ')
    client = LLMClient(_config(), cache_dir=tmp_path, client=fake)
    with pytest.raises(ExtractionError) as exc:
        client.extract("P", IMG, InvoiceData)
    assert exc.value.raw_text == '{"total_amount": "lots", '
    assert exc.value.stats.calls == 1 and exc.value.stats.prompt_tokens == 1200
    assert len(list(tmp_path.rglob("*.json"))) == 1  # raw response cached anyway
    with pytest.raises(ExtractionError):
        client.extract("P", IMG, InvoiceData)
    assert len(fake.requests) == 1


def test_schema_violation_raises():
    fake = FakeClient('{"line_items": "not a list", "total_amount": 5}')
    with pytest.raises(ExtractionError, match="InvoiceData"):
        LLMClient(_config(), cache_dir=None, client=fake).extract("P", IMG, InvoiceData)


def test_no_json_raises():
    fake = FakeClient("I cannot read this image.")
    with pytest.raises(ExtractionError) as exc:
        LLMClient(_config(), cache_dir=None, client=fake).extract("P", IMG, InvoiceData)
    assert "I cannot read this image." in str(exc.value)


@pytest.mark.parametrize("content", ["", None, "   "])
def test_empty_content_raises_with_finish_reason(tmp_path, content):
    fake = FakeClient(content, finish_reason="length")
    client = LLMClient(_config(), cache_dir=tmp_path, client=fake)
    with pytest.raises(ExtractionError, match="finish_reason='length'") as exc:
        client.extract("P", IMG, InvoiceData)
    assert exc.value.finish_reason == "length"
    assert exc.value.stats.completion_tokens == 300
    assert list(tmp_path.rglob("*.json")) == []  # empty output is not cached


# ---------------------------------------------------------------- images


def _decode(jpeg: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(jpeg))
    img.load()
    assert img.format == "JPEG" and img.mode == "RGB"
    return img


def test_load_png_downscales(tmp_path):
    path = tmp_path / "big.png"
    Image.new("RGBA", (3200, 1000), (255, 0, 0, 128)).save(path)
    (jpeg,) = load_images(path)
    img = _decode(jpeg)
    assert max(img.size) == MAX_SIDE_PX
    assert img.size == (1600, 500)


def test_small_image_not_upscaled(tmp_path):
    path = tmp_path / "small.webp"
    Image.new("RGB", (400, 300), "white").save(path)
    (jpeg,) = load_images(path)
    assert _decode(jpeg).size == (400, 300)


def test_exif_rotated_jpeg(tmp_path):
    path = tmp_path / "rot.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 CW to display
    Image.new("RGB", (800, 400), "white").save(path, exif=exif)
    (jpeg,) = load_images(path)
    assert _decode(jpeg).size == (400, 800)


def _pdf_bytes(pages: int) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page(width=595, height=842)  # A4 in points
        page.insert_text((72, 72), f"Invoice page {i + 1}")
    data = doc.tobytes()
    doc.close()
    return data


def test_two_page_pdf(tmp_path):
    path = tmp_path / "inv.pdf"
    path.write_bytes(_pdf_bytes(2))
    images = load_images(path)
    assert len(images) == 2
    for jpeg in images:
        img = _decode(jpeg)
        assert max(img.size) <= MAX_SIDE_PX
        assert img.size[1] > img.size[0]  # portrait


def test_pdf_page_cap_and_magic_bytes():
    # no .pdf extension: detected by magic bytes
    images = images_from_bytes(_pdf_bytes(PDF_MAX_PAGES + 2), "upload.bin")
    assert len(images) == PDF_MAX_PAGES


def test_unreadable_upload_raises():
    with pytest.raises(ValueError):
        images_from_bytes(b"definitely not an image", "x.jpg")
    with pytest.raises(ValueError):
        images_from_bytes(b"", "x.png")


# ---------------------------------------------------------------- config


def _no_dotenv(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda *a, **k: False)


def test_config_from_env(monkeypatch):
    _no_dotenv(monkeypatch)
    monkeypatch.setenv("BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("API_KEY", "ollama")
    monkeypatch.setenv("MODEL_NAME", "qwen3.5-9b-24k")
    monkeypatch.setenv("REASONING_EFFORT", "low")
    cfg = LLMConfig.from_env()
    assert cfg == LLMConfig(
        base_url="http://localhost:11434/v1", api_key="ollama", model="qwen3.5-9b-24k", reasoning_effort="low"
    )
    assert cfg.temperature == 0.0


@pytest.mark.parametrize("value", ["", "  ", None])
def test_config_empty_reasoning_effort_is_none(monkeypatch, value):
    _no_dotenv(monkeypatch)
    monkeypatch.setenv("BASE_URL", "u")
    monkeypatch.setenv("API_KEY", "k")
    monkeypatch.setenv("MODEL_NAME", "m")
    if value is None:
        monkeypatch.delenv("REASONING_EFFORT", raising=False)
    else:
        monkeypatch.setenv("REASONING_EFFORT", value)
    assert LLMConfig.from_env().reasoning_effort is None


def test_config_missing_vars(monkeypatch):
    _no_dotenv(monkeypatch)
    monkeypatch.setenv("BASE_URL", "u")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    with pytest.raises(RuntimeError, match="API_KEY, MODEL_NAME"):
        LLMConfig.from_env()
