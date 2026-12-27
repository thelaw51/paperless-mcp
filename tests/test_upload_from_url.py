"""Tests for the ``upload_document_from_url`` tool (download layer faked)."""

from __future__ import annotations

import dataclasses
import hashlib
from types import SimpleNamespace
from typing import Any

import pytest
from pypaperless.exceptions import TaskNotFoundError
from pypaperless.models import Task

from paperless_mcp.config import Settings
from paperless_mcp.tools import _task_polling, _url_fetch
from paperless_mcp.tools._errors import ToolResultError
from paperless_mcp.tools._url_fetch import FetchedFile, FetchLimits
from tests.conftest import build_mcp, call_tool, document, make_runtime, make_settings

PDF = b"%PDF-1.7\nbody\n%%EOF\n"
SHA = hashlib.sha256(PDF).hexdigest()
URL = "https://files.example.com/bill.pdf?sig=abc"


def url_settings(**overrides: Any) -> Settings:
    return dataclasses.replace(make_settings(), enable_url_upload=True, **overrides)


class FakeFetch:
    def __init__(self, result: FetchedFile | ToolResultError) -> None:
        self.result = result
        self.calls: list[tuple[str, FetchLimits]] = []

    async def __call__(self, url: str, limits: FetchLimits, **_kw: Any) -> FetchedFile:
        self.calls.append((url, limits))
        if isinstance(self.result, ToolResultError):
            raise self.result
        return self.result


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> FakeFetch:
    fake = FakeFetch(
        FetchedFile(content=PDF, filename="bill.pdf", host="files.example.com", redirects=0)
    )
    monkeypatch.setattr(_url_fetch, "fetch_pdf", fake)
    return fake


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(_task_polling, "asyncio", SimpleNamespace(sleep=_sleep))


def _task(status: str, *, document_ids: tuple[int, ...] = (), result_data: Any = None) -> Task:
    return Task.from_data(
        make_runtime(),
        {
            "id": 5,
            "task_id": "uuid-1",
            "task_type": "consume_file",
            "status": status,
            "related_document_ids": list(document_ids),
            "result_data": result_data,
        },
    )


# --- registration ------------------------------------------------------------


async def _names(settings: Settings, make_paperless: Any) -> set[str]:
    return {t.name for t in await build_mcp(settings, make_paperless()).list_tools()}


async def test_off_by_default(make_paperless: Any) -> None:
    assert "upload_document_from_url" not in await _names(make_settings(), make_paperless)


async def test_registered_when_enabled(make_paperless: Any) -> None:
    assert "upload_document_from_url" in await _names(url_settings(), make_paperless)


async def test_hidden_in_readonly_mode_even_when_enabled(make_paperless: Any) -> None:
    names = await _names(url_settings(readonly=True), make_paperless)
    assert "upload_document_from_url" not in names


async def test_advertises_an_open_world_additive_write(make_paperless: Any) -> None:
    tools = {t.name: t for t in await build_mcp(url_settings(), make_paperless()).list_tools()}
    hints = tools["upload_document_from_url"].annotations
    assert hints is not None
    assert hints.open_world_hint is True
    assert hints.read_only_hint is False
    assert hints.destructive_hint is False
    assert hints.idempotent_hint is False
    assert tools["upload_document_from_url"].title == "Upload document from url"
    # The schema mirrors upload_document's metadata arguments, url replacing the file.
    upload = set(tools["upload_document"].input_schema["properties"])
    from_url = set(tools["upload_document_from_url"].input_schema["properties"])
    assert from_url == (upload - {"filename", "content_base64"}) | {"url"}


# --- behaviour ---------------------------------------------------------------


async def test_downloads_then_queues(make_paperless: Any, fetched: FakeFetch) -> None:
    paperless = make_paperless()
    paperless.documents.save_returns = "uuid-1"
    mcp = build_mcp(url_settings(url_max_bytes=12345), paperless)

    result = await call_tool(
        mcp, "upload_document_from_url", url=URL, title="Bill", tag_ids=[3], created="2026-12-01"
    )

    assert result == {
        "task_uuid": "uuid-1",
        "filename": "bill.pdf",
        "size_bytes": len(PDF),
        "source_host": "files.example.com",
        "sha256": SHA,
    }
    assert fetched.calls == [(URL, FetchLimits(max_bytes=12345))]
    assert paperless.documents.filter_calls[0]["checksum__iexact"] == SHA
    draft = paperless.documents.save_calls[0]
    assert draft.document == PDF
    assert draft.filename == "bill.pdf"
    assert draft.title == "Bill"
    assert draft.tags == [3]


async def test_poll_returns_the_document_id(
    make_paperless: Any, fetched: FakeFetch, no_sleep: None
) -> None:
    paperless = make_paperless()
    paperless.documents.save_returns = "uuid-1"
    paperless.tasks.get_result = _task("success", document_ids=(77,))
    mcp = build_mcp(url_settings(), paperless)

    result = await call_tool(mcp, "upload_document_from_url", url=URL, poll=True)

    assert result["document_id"] == 77
    assert result["status"] == "success"
    assert "error" not in result


async def test_poll_task_lookup_error_keeps_the_uuid(
    make_paperless: Any, fetched: FakeFetch, no_sleep: None
) -> None:
    paperless = make_paperless()
    paperless.documents.save_returns = "uuid-1"
    paperless.tasks.get_raises = TaskNotFoundError("uuid-1")
    paperless.tasks.get_result = None
    mcp = build_mcp(url_settings(), paperless)

    result = await call_tool(
        mcp, "upload_document_from_url", url=URL, poll=True, poll_timeout_seconds=1
    )
    assert result["task_uuid"] == "uuid-1"


async def test_a_visible_duplicate_is_not_uploaded(make_paperless: Any, fetched: FakeFetch) -> None:
    paperless = make_paperless()
    paperless.documents.filter_results = [document(12, title="Old bill")]
    mcp = build_mcp(url_settings(), paperless)

    result = await call_tool(mcp, "upload_document_from_url", url=URL)

    assert result["error"] == "duplicate"
    assert result["document_id"] == 12
    assert result["title"] == "Old bill"
    assert result["sha256"] == SHA
    assert paperless.documents.save_calls == []


async def test_a_duplicate_paperless_rejects_is_reported(
    make_paperless: Any, fetched: FakeFetch, no_sleep: None
) -> None:
    paperless = make_paperless()
    paperless.documents.save_returns = "uuid-1"
    paperless.tasks.get_result = _task(
        "failure", result_data={"duplicate_of": 4, "duplicate_in_trash": True}
    )
    mcp = build_mcp(url_settings(), paperless)

    result = await call_tool(mcp, "upload_document_from_url", url=URL, poll=True)

    assert result["error"] == "duplicate"
    assert result["duplicate_of"] == 4
    assert result["duplicate_in_trash"] is True
    assert result["task_uuid"] == "uuid-1"


async def test_a_plain_failure_is_not_called_a_duplicate(
    make_paperless: Any, fetched: FakeFetch, no_sleep: None
) -> None:
    paperless = make_paperless()
    paperless.documents.save_returns = "uuid-1"
    paperless.tasks.get_result = _task("failure", result_data={"error": "OCR failed"})
    mcp = build_mcp(url_settings(), paperless)

    result = await call_tool(mcp, "upload_document_from_url", url=URL, poll=True)
    assert result["status"] == "failure"
    assert "error" not in result


async def test_download_refusals_pass_through(
    make_paperless: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeFetch(ToolResultError("blocked_address", "nope", host="x", address="10.0.0.1"))
    monkeypatch.setattr(_url_fetch, "fetch_pdf", fake)
    paperless = make_paperless()
    mcp = build_mcp(url_settings(), paperless)

    result = await call_tool(mcp, "upload_document_from_url", url="https://x/a.pdf")

    assert result == {
        "error": "blocked_address",
        "detail": "nope",
        "host": "x",
        "address": "10.0.0.1",
    }
    assert paperless.documents.save_calls == []


async def test_the_real_fetcher_refuses_http_through_the_tool(make_paperless: Any) -> None:
    paperless = make_paperless()
    mcp = build_mcp(url_settings(), paperless)
    result = await call_tool(mcp, "upload_document_from_url", url="http://files.example.com/a.pdf")
    assert result["error"] == "url_not_allowed"
    assert paperless.documents.save_calls == []


async def test_the_real_fetcher_refuses_loopback_through_the_tool(make_paperless: Any) -> None:
    paperless = make_paperless()
    mcp = build_mcp(url_settings(), paperless)
    result = await call_tool(mcp, "upload_document_from_url", url="https://127.0.0.1/a.pdf")
    assert result["error"] == "blocked_address"


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"created": "not a date"}, "created"),
        ({"poll": True, "poll_timeout_seconds": 0}, "poll_timeout_seconds"),
    ],
)
async def test_bad_arguments_fail_before_downloading(
    make_paperless: Any, fetched: FakeFetch, kwargs: dict[str, Any], fragment: str
) -> None:
    mcp = build_mcp(url_settings(), make_paperless())
    result = await call_tool(mcp, "upload_document_from_url", url=URL, **kwargs)
    assert result["error"] == "invalid_argument"
    assert fragment in result["cause"]
    assert fetched.calls == []
