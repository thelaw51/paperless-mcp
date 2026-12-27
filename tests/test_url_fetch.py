"""Tests for the guarded downloader behind ``upload_document_from_url``.

No network: :class:`GuardedBackend` gets a fake resolver and a fake socket layer,
so every test sees exactly which address a connection went to and which bytes
went out on it.
"""

from __future__ import annotations

import ipaddress
import ssl
from collections.abc import Iterable
from typing import Any

import anyio
import httpcore
import httpx
import pytest

from paperless_mcp.tools import _url_fetch
from paperless_mcp.tools._errors import ToolInputError, ToolResultError
from paperless_mcp.tools._url_fetch import (
    FetchLimits,
    GuardedBackend,
    check_url,
    fetch_pdf,
    is_blocked,
    is_pdf,
    safe_filename,
    system_resolver,
)

PDF = b"%PDF-1.7\n1 0 obj << >> endobj\ntrailer << >>\n%%EOF\n"
PUBLIC_V4 = "93.184.215.14"
PUBLIC_V4_B = "1.1.1.1"
PUBLIC_V6 = "2606:4700:4700::1111"


def http(
    status: int = 200,
    body: bytes = b"",
    headers: Iterable[tuple[str, str]] = (),
    *,
    length: bool = True,
) -> bytes:
    """Serialize one HTTP/1.1 response that closes its connection."""
    lines = [f"HTTP/1.1 {status} X", "Connection: close"]
    lines += [f"{key}: {value}" for key, value in headers]
    if length:
        lines.append(f"Content-Length: {len(body)}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode() + body


def chunked(body: bytes, size: int) -> bytes:
    parts = [body[i : i + size] for i in range(0, len(body), size)]
    encoded = b"".join(f"{len(p):x}\r\n".encode() + p + b"\r\n" for p in parts)
    return http(200, encoded + b"0\r\n\r\n", [("Transfer-Encoding", "chunked")], length=False)


class FakeStream(httpcore.AsyncNetworkStream):
    def __init__(self, reply: bytes, *, stall: float = 0.0, read_error: Exception | None = None):
        self._chunks = [reply[i : i + 4096] for i in range(0, len(reply), 4096)]
        self.written = b""
        self.server_hostname: str | None = None
        self._stall = stall
        self._read_error = read_error

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        if self._read_error is not None:
            raise self._read_error
        if self._stall:
            await anyio.sleep(self._stall)
        return self._chunks.pop(0) if self._chunks else b""

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self.written += buffer

    async def aclose(self) -> None:
        return None

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        self.server_hostname = server_hostname
        return self

    def get_extra_info(self, info: str) -> Any:
        return None


class FakeSockets(httpcore.AsyncNetworkBackend):
    """Answers each connection with the next reply scripted for that address."""

    def __init__(self, replies: dict[str, list[bytes]], **stream_kw: Any) -> None:
        self.replies = replies
        self.connected: list[tuple[str, int]] = []
        self.streams: list[FakeStream] = []
        self.refuse: set[str] = set()
        self.slept: list[float] = []
        self._stream_kw = stream_kw

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        self.connected.append((host, port))
        if host in self.refuse:
            raise httpcore.ConnectError(f"refused by {host}")
        stream = FakeStream(self.replies[host].pop(0), **self._stream_kw)
        self.streams.append(stream)
        return stream

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)


def resolver(table: dict[str, list[str]]) -> Any:
    async def _resolve(host: str, port: int) -> list[str]:
        return table[host]

    return _resolve


def guarded(
    replies: dict[str, list[bytes]],
    names: dict[str, list[str]] | None = None,
    **stream_kw: Any,
) -> tuple[GuardedBackend, FakeSockets]:
    sockets = FakeSockets(replies, **stream_kw)
    table = {"files.example.com": [PUBLIC_V4], "cdn.example.net": [PUBLIC_V4_B]}
    table.update(names or {})
    return GuardedBackend(resolver=resolver(table), inner=sockets), sockets


async def fetch(url: str, backend: Any, **limits: Any) -> Any:
    return await fetch_pdf(url, FetchLimits(**limits), backend=backend)


async def refused(url: str, backend: Any = None, **limits: Any) -> dict[str, Any]:
    with pytest.raises(ToolResultError) as info:
        await fetch_pdf(url, FetchLimits(**limits), backend=backend)
    return info.value.payload


# --- addresses ---------------------------------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "127.8.9.10",
        "10.1.2.3",
        "172.16.32.1",  # Docker gateway on this host
        "172.31.255.255",
        "192.168.0.100",  # the NAS
        "169.254.169.254",  # cloud metadata
        "100.64.0.1",  # CGNAT / Tailscale
        "0.0.0.0",
        "224.0.0.1",
        "239.255.255.250",
        "255.255.255.255",
        "198.18.0.1",
        "192.0.0.8",
        "::1",
        "::",
        "::ffff:127.0.0.1",
        "::ffff:8.8.8.8",  # mapped addresses are refused whatever they embed
        "64:ff9b::a00:1",  # NAT64 of 10.0.0.1
        "64:ff9b::808:808",  # NAT64 of a public address: still refused
        "2002:c0a8:0064::1",  # 6to4 of 192.168.0.100
        "2001:0:4136:e378::1",  # Teredo
        "fdd0::1",  # Docker ULA here
        "fc00::1",
        "fe80::1",
        "fec0::1",
        "ff02::1",
        "100::1",
    ],
)
def test_non_public_addresses_are_blocked(address: str) -> None:
    assert is_blocked(ipaddress.ip_address(address))


@pytest.mark.parametrize("address", [PUBLIC_V4, PUBLIC_V4_B, "8.8.8.8", PUBLIC_V6])
def test_public_addresses_are_allowed(address: str) -> None:
    assert not is_blocked(ipaddress.ip_address(address))


# --- URL rules ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "fragment"),
    [
        ("http://files.example.com/a.pdf", "https"),
        ("ftp://files.example.com/a.pdf", "https"),
        ("file:///etc/passwd", "https"),
        ("https://user:secret@files.example.com/a.pdf", "user name or password"),
        ("https://user@files.example.com/a.pdf", "user name or password"),
        ("https://files.example.com:8443/a.pdf", "443"),
        ("https://files.example.com:80/a.pdf", "443"),
        ("https:///a.pdf", "no host"),
    ],
)
def test_check_url_refuses(url: str, fragment: str) -> None:
    with pytest.raises(ToolResultError) as info:
        check_url(url)
    assert info.value.payload["error"] == "url_not_allowed"
    assert fragment in info.value.payload["detail"]


def test_check_url_rejects_garbage_as_an_argument_error() -> None:
    with pytest.raises(ToolInputError):
        check_url("https://[::1")


def test_check_url_accepts_explicit_443_and_drops_the_fragment() -> None:
    url = check_url("  https://files.example.com:443/a.pdf?x=1#page=2 ")
    assert url.host == "files.example.com"
    assert url.fragment == ""
    assert url.query == b"x=1"


# --- the happy path ----------------------------------------------------------


async def test_downloads_a_pdf_from_the_checked_address_with_bare_headers() -> None:
    backend, sockets = guarded({PUBLIC_V4: [http(200, PDF)]})
    got = await fetch("https://files.example.com/docs/Invoice%202026.pdf?sig=SECRET", backend)

    assert got.content == PDF
    assert got.filename == "Invoice 2026.pdf"
    assert got.host == "files.example.com"
    assert got.redirects == 0
    # The socket went to the address that was checked, on 443 ...
    assert sockets.connected == [(PUBLIC_V4, 443)]
    # ... while TLS verifies the certificate against the hostname, not the IP.
    stream = sockets.streams[0]
    assert stream.server_hostname == "files.example.com"
    request = stream.written.decode("latin-1")
    head, _, _ = request.partition("\r\n\r\n")
    lines = head.split("\r\n")
    assert lines[0] == "GET /docs/Invoice%202026.pdf?sig=SECRET HTTP/1.1"
    names = sorted(line.split(":", 1)[0].lower() for line in lines[1:])
    # Exactly these headers and nothing else: no Authorization, no Cookie, no token.
    assert names == ["accept", "accept-encoding", "host", "user-agent"]
    assert "Accept-Encoding: identity" in lines
    assert "Host: files.example.com" in lines


async def test_ipv6_literal_public_host_gets_a_bracketed_host_header() -> None:
    backend, sockets = guarded({PUBLIC_V6: [http(200, PDF)]})
    got = await fetch(f"https://[{PUBLIC_V6}]/x.pdf", backend)
    assert got.content == PDF
    assert sockets.connected == [(PUBLIC_V6, 443)]
    assert f"Host: [{PUBLIC_V6}]" in sockets.streams[0].written.decode()


async def test_content_disposition_names_the_file() -> None:
    backend, _ = guarded(
        {PUBLIC_V4: [http(200, PDF, [("Content-Disposition", 'attachment; filename="Bill.PDF"')])]}
    )
    got = await fetch("https://files.example.com/download?id=3", backend)
    assert got.filename == "Bill.pdf"


async def test_chunked_body_is_reassembled() -> None:
    backend, _ = guarded({PUBLIC_V4: [chunked(PDF, 7)]})
    got = await fetch("https://files.example.com/a.pdf", backend)
    assert got.content == PDF


async def test_second_address_is_tried_when_the_first_refuses() -> None:
    backend, sockets = guarded(
        {PUBLIC_V4_B: [http(200, PDF)]}, {"files.example.com": [PUBLIC_V4, PUBLIC_V4_B]}
    )
    sockets.refuse.add(PUBLIC_V4)
    got = await fetch("https://files.example.com/a.pdf", backend)
    assert got.content == PDF
    assert sockets.connected == [(PUBLIC_V4, 443), (PUBLIC_V4_B, 443)]


async def test_duplicate_resolver_answers_are_tried_once() -> None:
    backend, sockets = guarded({}, {"files.example.com": [PUBLIC_V4, PUBLIC_V4]})
    sockets.refuse.add(PUBLIC_V4)
    payload = await refused("https://files.example.com/a.pdf", backend)
    assert payload["error"] == "download_failed"
    assert sockets.connected == [(PUBLIC_V4, 443)]


# --- blocked addresses -------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/a.pdf",
        "https://192.168.0.100/a.pdf",
        "https://172.16.32.1/a.pdf",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/a.pdf",
        "https://[::ffff:127.0.0.1]/a.pdf",
        "https://[fdd0::2]/a.pdf",
    ],
)
async def test_ip_literals_are_refused_before_any_socket(url: str) -> None:
    backend, sockets = guarded({})
    payload = await refused(url, backend)
    assert payload["error"] == "blocked_address"
    assert sockets.connected == []


async def test_a_public_name_resolving_to_a_private_address_is_refused() -> None:
    backend, sockets = guarded({}, {"evil.example.com": ["192.168.0.100"]})
    payload = await refused("https://evil.example.com/a.pdf", backend)
    assert payload == {
        "error": "blocked_address",
        "detail": payload["detail"],
        "host": "evil.example.com",
        "address": "192.168.0.100",
    }
    assert sockets.connected == []


async def test_one_private_answer_among_public_ones_refuses_the_host() -> None:
    backend, sockets = guarded({}, {"mixed.example.com": [PUBLIC_V4, "10.0.0.5"]})
    payload = await refused("https://mixed.example.com/a.pdf", backend)
    assert payload["error"] == "blocked_address"
    assert payload["address"] == "10.0.0.5"
    assert sockets.connected == []


async def test_a_scoped_address_is_refused() -> None:
    backend, _ = guarded({}, {"scoped.example.com": ["fe80::1%eth0"]})
    payload = await refused("https://scoped.example.com/a.pdf", backend)
    assert payload["error"] == "blocked_address"


async def test_default_backend_refuses_loopback_without_a_socket() -> None:
    """The production path: no injected backend, no network needed to refuse."""
    payload = await refused("https://127.0.0.1/a.pdf")
    assert payload["error"] == "blocked_address"


# --- redirects ---------------------------------------------------------------


async def test_redirects_are_followed_and_rechecked() -> None:
    backend, sockets = guarded(
        {
            PUBLIC_V4: [http(302, headers=[("Location", "https://cdn.example.net/f/1")])],
            PUBLIC_V4_B: [http(307, headers=[("Location", "/f/real.pdf")]), http(200, PDF)],
        }
    )
    got = await fetch("https://files.example.com/a", backend)
    assert got.content == PDF
    assert got.redirects == 2
    assert got.host == "cdn.example.net"
    assert got.filename == "real.pdf"
    assert sockets.connected == [(PUBLIC_V4, 443), (PUBLIC_V4_B, 443), (PUBLIC_V4_B, 443)]
    assert sockets.streams[2].written.startswith(b"GET /f/real.pdf HTTP/1.1")


async def test_redirect_to_a_private_host_is_refused() -> None:
    backend, sockets = guarded(
        {PUBLIC_V4: [http(302, headers=[("Location", "https://intranet.example.com/x")])]},
        {"intranet.example.com": ["172.16.5.1"]},
    )
    payload = await refused("https://files.example.com/a", backend)
    assert payload["error"] == "blocked_address"
    assert payload["host"] == "intranet.example.com"
    assert sockets.connected == [(PUBLIC_V4, 443)]


async def test_redirect_to_a_private_ip_literal_is_refused() -> None:
    backend, sockets = guarded(
        {PUBLIC_V4: [http(301, headers=[("Location", "https://127.0.0.1:443/admin")])]}
    )
    payload = await refused("https://files.example.com/a", backend)
    assert payload["error"] == "blocked_address"
    assert sockets.connected == [(PUBLIC_V4, 443)]


@pytest.mark.parametrize(
    "location",
    [
        "http://files.example.com/a.pdf",
        "https://files.example.com:8010/a.pdf",
        "https://joe:pw@cdn.example.net/a.pdf",
    ],
)
async def test_redirect_that_breaks_a_url_rule_is_refused(location: str) -> None:
    backend, sockets = guarded({PUBLIC_V4: [http(302, headers=[("Location", location)])]})
    payload = await refused("https://files.example.com/a", backend)
    assert payload["error"] == "url_not_allowed"
    assert payload["detail"].startswith("A redirect broke a URL rule")
    assert payload["redirect"] == 1
    assert len(sockets.connected) == 1


async def test_redirect_limit() -> None:
    loop = http(302, headers=[("Location", "/again")])
    backend, sockets = guarded({PUBLIC_V4: [loop] * 10})
    payload = await refused("https://files.example.com/a", backend, max_redirects=3)
    assert payload["error"] == "too_many_redirects"
    assert len(sockets.connected) == 4


async def test_redirect_without_location() -> None:
    backend, _ = guarded({PUBLIC_V4: [http(302)]})
    payload = await refused("https://files.example.com/a", backend)
    assert payload["error"] == "download_failed"
    assert "Location" in payload["detail"]


async def test_redirect_to_an_unparsable_location() -> None:
    backend, _ = guarded({PUBLIC_V4: [http(302, headers=[("Location", "https://[::1")])]})
    payload = await refused("https://files.example.com/a", backend)
    assert payload["error"] == "download_failed"
    assert "invalid URL" in payload["detail"]


# --- limits ------------------------------------------------------------------


async def test_declared_length_over_the_cap_is_refused_before_reading() -> None:
    backend, _ = guarded({PUBLIC_V4: [http(200, PDF)]})
    payload = await refused("https://files.example.com/a.pdf", backend, max_bytes=10)
    assert payload["error"] == "file_too_large"
    assert payload["size_bytes"] == len(PDF)
    assert payload["max_bytes"] == 10


async def test_streamed_body_over_the_cap_is_cut_off() -> None:
    backend, _ = guarded({PUBLIC_V4: [chunked(PDF * 50, 64)]})
    payload = await refused("https://files.example.com/a.pdf", backend, max_bytes=len(PDF) * 2)
    assert payload["error"] == "file_too_large"
    assert "stopped" in payload["detail"]


async def test_overall_deadline() -> None:
    backend, _ = guarded({PUBLIC_V4: [http(200, PDF)]}, stall=1.0)
    payload = await refused("https://files.example.com/a.pdf", backend, total_timeout=0.05)
    assert payload["error"] == "download_timeout"
    assert "0.05" in payload["detail"]


async def test_read_timeout_from_the_socket_layer() -> None:
    backend, _ = guarded({PUBLIC_V4: [b""]}, read_error=httpcore.ReadTimeout("slow"))
    payload = await refused("https://files.example.com/a.pdf", backend)
    assert payload["error"] == "download_timeout"
    assert payload["cause"] == "ReadTimeout"


async def test_dns_timeout() -> None:
    async def slow(host: str, port: int) -> list[str]:
        await anyio.sleep(1)
        return [PUBLIC_V4]  # pragma: no cover - cancelled before this

    backend = GuardedBackend(resolver=slow, inner=FakeSockets({}))
    payload = await refused("https://files.example.com/a.pdf", backend, connect_timeout=0.05)
    assert payload["error"] == "download_timeout"
    assert payload["cause"] == "ConnectTimeout"


async def test_dns_failure() -> None:
    async def broken(host: str, port: int) -> list[str]:
        raise OSError("Name or service not known")

    backend = GuardedBackend(resolver=broken, inner=FakeSockets({}))
    payload = await refused("https://nowhere.example.com/a.pdf", backend)
    assert payload["error"] == "download_failed"
    assert "DNS lookup" in payload["cause"]


async def test_dns_with_no_answers() -> None:
    backend, _ = guarded({}, {"empty.example.com": []})
    payload = await refused("https://empty.example.com/a.pdf", backend)
    assert payload["error"] == "download_failed"
    assert "no addresses" in payload["cause"]


async def test_malformed_response() -> None:
    backend, _ = guarded({PUBLIC_V4: [b"NOT HTTP AT ALL\r\n\r\n"]})
    payload = await refused("https://files.example.com/a.pdf", backend)
    assert payload["error"] == "download_failed"
    assert "malformed" in payload["detail"]


# --- what came back ----------------------------------------------------------


async def test_http_error_status() -> None:
    backend, _ = guarded({PUBLIC_V4: [http(404, b"nope")]})
    payload = await refused("https://files.example.com/a.pdf", backend)
    assert payload["error"] == "download_failed"
    assert payload["status"] == 404


async def test_empty_body() -> None:
    backend, _ = guarded({PUBLIC_V4: [http(200, b"")]})
    payload = await refused("https://files.example.com/a.pdf", backend)
    assert payload["error"] == "not_a_pdf"
    assert "empty" in payload["detail"]


async def test_html_served_as_pdf_is_refused() -> None:
    body = b"<html><body>Login required</body></html>"
    backend, _ = guarded({PUBLIC_V4: [http(200, body, [("Content-Type", "application/pdf")])]})
    payload = await refused("https://files.example.com/a.pdf", backend)
    assert payload["error"] == "not_a_pdf"
    assert "content_encoding" not in payload


async def test_compressed_body_is_reported() -> None:
    backend, _ = guarded({PUBLIC_V4: [http(200, b"\x1f\x8b junk", [("Content-Encoding", "gzip")])]})
    payload = await refused("https://files.example.com/a.pdf", backend)
    assert payload["error"] == "not_a_pdf"
    assert payload["content_encoding"] == "gzip"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (PDF, True),
        (b"%PDF-2.0\n...%%EOF", True),
        (b"%PDF-1.4\n" + b"x" * 5000 + b"%%EOF\r\n", True),
        (b"%PDF-1.4\n%%EOF" + b"x" * 2000, False),  # marker not near the end
        (b" %PDF-1.4\n%%EOF", False),  # header not at offset 0
        (b"%PDF-\n%%EOF", False),
        (b"PK\x03\x04 zip %%EOF", False),
        (b"", False),
    ],
)
def test_is_pdf(content: bytes, expected: bool) -> None:
    assert is_pdf(content) is expected


@pytest.mark.parametrize(
    ("path", "disposition", "expected"),
    [
        ("/a/b/report.pdf", None, "report.pdf"),
        ("/a/b/report", None, "report.pdf"),
        ("/", None, "download.pdf"),
        ("/..%2F..%2Fetc%2Fpasswd", None, "passwd.pdf"),
        ("/x", 'attachment; filename="../../etc/passwd"', "etc_passwd.pdf"),
        ("/x", "attachment; filename*=UTF-8''na%C3%AFve%20bill.pdf", "na_ve bill.pdf"),
        ("/x", 'inline; filename="Q1 <script>.pdf"', "Q1 _script.pdf"),
        ("/x", "inline", "x.pdf"),
        ("/" + "a" * 300 + ".pdf", None, "a" * 116 + ".pdf"),
        ("/.pdf", None, "download.pdf"),
    ],
)
def test_safe_filename(path: str, disposition: str | None, expected: str) -> None:
    assert safe_filename(httpx.URL("https://h.example" + path), disposition) == expected


# --- backend odds and ends ---------------------------------------------------


async def test_unix_sockets_are_refused() -> None:
    with pytest.raises(httpcore.ConnectError):
        await GuardedBackend(inner=FakeSockets({})).connect_unix_socket("/var/run/docker.sock")


async def test_sleep_is_delegated() -> None:
    sockets = FakeSockets({})
    await GuardedBackend(inner=sockets).sleep(0.5)
    assert sockets.slept == [0.5]


async def test_system_resolver_resolves_localhost() -> None:
    addresses = await system_resolver("localhost", 443)
    assert addresses
    assert all(is_blocked(ipaddress.ip_address(a)) for a in addresses)


def test_module_logs_under_the_package_logger() -> None:
    assert _url_fetch.log.name == "paperless_mcp.tools._url_fetch"
