"""Fetch a PDF from a public https URL without letting the URL reach anything private.

``upload_document_from_url`` hands a URL the model was given to this server, which
sits inside a network that can reach Paperless, the LAN and every other container.
A plain HTTP client would fetch whatever the URL names, so this module is the
boundary that stops it being used to reach in (SSRF):

- **https only, port 443 only, no ``user:pass@``.** Checked for the first URL and
  again for every redirect target.
- **The address check happens where the socket is opened.** :class:`GuardedBackend`
  is the network backend of the connection pool: it resolves the host itself,
  rejects the connection if *any* resolved address is not public, and then connects
  to the address it checked. Checking a name and letting the client resolve it again
  would leave a window for DNS rebinding; here there is no second lookup. TLS still
  verifies the certificate against the hostname, because httpcore passes the URL's
  host as ``server_hostname``, not the IP.
- **Nothing but the request line and three fixed headers goes out.** The pool is a
  bare ``httpcore`` pool, built per call: no cookie jar, no auth, no environment
  proxies, no connection shared with the Paperless client. The Paperless token lives
  in a different client and cannot reach this one.
- **Bounded:** a redirect limit, connect/read timeouts plus an overall deadline, a
  byte cap enforced from ``Content-Length`` *and* while streaming, and
  ``Accept-Encoding: identity`` so the cap counts what lands in memory.
- **Only PDFs:** the bytes must start with a ``%PDF-x.y`` header and carry ``%%EOF``
  in their last kilobyte. The server's ``Content-Type`` is not trusted.

Every refusal is a :class:`ToolResultError` with its own code, so the model can tell
"this URL is not allowed" from "the site is down".
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import ssl
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Final
from urllib.parse import unquote

import anyio
import httpcore
import httpx

from ._errors import ToolInputError, ToolResultError

log = logging.getLogger(__name__)

type IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
type Resolver = Callable[[str, int], Awaitable[list[str]]]

#: Networks refused on top of everything :attr:`ipaddress.IPv4Address.is_global`
#: already excludes. Most are non-global anyway and listed so the intent survives a
#: change in the stdlib tables; the IPv6 transition prefixes are listed because they
#: *embed* an IPv4 address and a gateway would route to it.
_BLOCKED_NETWORKS: Final[tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]] = tuple(
    ipaddress.ip_network(net)
    for net in (
        "0.0.0.0/8",  # "this network"
        "10.0.0.0/8",  # private
        "100.64.0.0/10",  # carrier-grade NAT, Tailscale
        "127.0.0.0/8",  # loopback
        "169.254.0.0/16",  # link-local, cloud metadata
        "172.16.0.0/12",  # private; Docker's address pool here
        "192.0.0.0/24",  # IETF protocol assignments
        "192.168.0.0/16",  # private; the LAN
        "198.18.0.0/15",  # benchmarking
        "224.0.0.0/4",  # multicast
        "240.0.0.0/4",  # reserved, broadcast
        "::/128",  # unspecified
        "::1/128",  # loopback
        "::ffff:0:0/96",  # IPv4-mapped
        "64:ff9b::/96",  # NAT64
        "64:ff9b:1::/48",  # local-use NAT64
        "100::/64",  # discard
        "2001::/32",  # Teredo
        "2002::/16",  # 6to4
        "fc00::/7",  # unique local; Docker's fdd0::/48 here
        "fe80::/10",  # link-local
        "fec0::/10",  # deprecated site-local
        "ff00::/8",  # multicast
    )
)

_REDIRECT_STATUSES: Final = frozenset({301, 302, 303, 307, 308})
_PDF_HEADER: Final = re.compile(rb"%PDF-[12]\.[0-9]")
_PDF_TRAILER_WINDOW: Final = 1024
_FILENAME_UNSAFE: Final = re.compile(r"[^A-Za-z0-9._ -]+")
_DEFAULT_FILENAME: Final = "download.pdf"
_MAX_FILENAME: Final = 120
_USER_AGENT: Final = b"paperless-mcp-url-upload/1"


@dataclass(frozen=True, slots=True)
class FetchLimits:
    """The bounds one download runs under.

    Args:
        max_bytes: The largest body accepted.
        max_redirects: How many redirects are followed before giving up.
        connect_timeout: Seconds for DNS plus TCP plus TLS on one hop.
        read_timeout: Seconds without a byte arriving before the read is abandoned.
        total_timeout: Seconds for the whole download, redirects included.
    """

    max_bytes: int = 100 * 1024 * 1024
    max_redirects: int = 5
    connect_timeout: float = 10.0
    read_timeout: float = 30.0
    total_timeout: float = 120.0


@dataclass(frozen=True, slots=True)
class FetchedFile:
    """A downloaded and checked PDF."""

    content: bytes
    filename: str
    host: str
    redirects: int


class BlockedAddressError(Exception):
    """Raised inside the network backend when a host resolves to a refused address."""

    def __init__(self, host: str, address: str | None) -> None:
        super().__init__(host)
        self.host = host
        self.address = address


def is_blocked(address: IPAddress) -> bool:
    """Return whether *address* is one this server must never connect to."""
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        # Normalise ::ffff:a.b.c.d so the IPv4 tables decide it, whatever they say.
        return True
    if not address.is_global or address.is_multicast:
        return True
    return any(address in network for network in _BLOCKED_NETWORKS)


async def system_resolver(host: str, port: int) -> list[str]:
    """Resolve *host* through the system resolver, every address family."""
    infos = await anyio.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


class GuardedBackend(httpcore.AsyncNetworkBackend):
    """A network backend that only opens TCP connections to public addresses.

    Args:
        resolver: Turns a host name into addresses. Injected by the tests.
        inner: The backend that opens the actual socket.
    """

    def __init__(
        self,
        resolver: Resolver = system_resolver,
        inner: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        self._resolver = resolver
        self._inner = inner if inner is not None else httpcore.AnyIOBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        """Resolve *host*, refuse any non-public answer, connect to a checked one."""
        addresses = await self._addresses(host, port, timeout)
        last_error: Exception | None = None
        for address in addresses:
            try:
                return await self._inner.connect_tcp(
                    address,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last_error = exc
        # _addresses never returns an empty list, so the loop ran and failed.
        raise last_error or httpcore.ConnectError(f"No address of {host} accepted a connection")

    async def _addresses(self, host: str, port: int, timeout: float | None) -> list[str]:
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        if literal is not None:
            raw = [str(literal)]
        else:
            try:
                with anyio.fail_after(timeout):
                    raw = await self._resolver(host, port)
            except TimeoutError as exc:
                raise httpcore.ConnectTimeout(f"DNS lookup for {host} timed out") from exc
            except OSError as exc:
                raise httpcore.ConnectError(f"DNS lookup for {host} failed: {exc}") from exc
        if not raw:
            raise httpcore.ConnectError(f"DNS lookup for {host} returned no addresses")
        checked: list[str] = []
        for text in raw:
            # getaddrinfo may append a scope ("fe80::1%eth0"); a scoped address is
            # link-local by definition.
            if "%" in text:
                raise BlockedAddressError(host, text)
            address = ipaddress.ip_address(text)
            if is_blocked(address):
                raise BlockedAddressError(host, str(address))
            if str(address) not in checked:
                checked.append(str(address))
        return checked

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        """Refuse: a download never goes over a local socket."""
        del path, timeout, socket_options
        raise httpcore.ConnectError("Unix sockets are not allowed")

    async def sleep(self, seconds: float) -> None:
        """Delegate to the inner backend."""
        await self._inner.sleep(seconds)


def check_url(raw: str) -> httpx.URL:
    """Parse *raw* and enforce the URL rules, or raise :class:`ToolResultError`.

    Raises:
        ToolInputError: When *raw* is not a URL at all.
        ToolResultError: ``url_not_allowed`` for a URL that parses but breaks a rule.
    """
    try:
        url = httpx.URL(raw.strip())
    except (httpx.InvalidURL, TypeError, ValueError) as exc:
        raise ToolInputError(f"url is not a valid URL: {exc}") from exc
    if url.scheme != "https":
        raise ToolResultError(
            "url_not_allowed", "Only https:// URLs are allowed.", scheme=url.scheme or None
        )
    if not url.host:
        raise ToolResultError("url_not_allowed", "The URL has no host.")
    if url.userinfo:
        raise ToolResultError(
            "url_not_allowed", "URLs with a user name or password in them are not allowed."
        )
    if url.port not in (None, 443):
        raise ToolResultError(
            "url_not_allowed", "Only the default https port (443) is allowed.", port=url.port
        )
    return url.copy_with(fragment=None)


def _request_target(url: httpx.URL) -> httpcore.URL:
    return httpcore.URL(scheme=b"https", host=url.raw_host, port=443, target=url.raw_path)


def _host_header(url: httpx.URL) -> bytes:
    host = url.raw_host
    return b"[" + host + b"]" if b":" in host else host


def _header(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
    for key, value in headers:
        if key.lower() == name:
            return value.decode("latin-1")
    return None


def is_pdf(content: bytes) -> bool:
    """Return whether *content* has a PDF header and an end-of-file marker."""
    return _PDF_HEADER.match(content) is not None and b"%%EOF" in content[-_PDF_TRAILER_WINDOW:]


def safe_filename(url: httpx.URL, disposition: str | None) -> str:
    """Derive a harmless ``.pdf`` filename from the response or the URL path."""
    candidate = ""
    if disposition:
        match = re.search(r"filename\*=(?:UTF-8'')?([^;]+)", disposition, re.IGNORECASE)
        match = match or re.search(r'filename="?([^";]+)"?', disposition, re.IGNORECASE)
        if match:
            candidate = unquote(match.group(1).strip().strip('"'))
    if not candidate:
        candidate = unquote(url.path.rsplit("/", 1)[-1])
    name = _FILENAME_UNSAFE.sub("_", candidate.replace("/", "_").replace("\\", "_"))
    if name.lower().endswith(".pdf"):
        name = name[:-4]
    name = name.strip(" ._")
    if not name:
        return _DEFAULT_FILENAME
    return name[: _MAX_FILENAME - 4] + ".pdf"


async def fetch_pdf(
    raw_url: str,
    limits: FetchLimits,
    *,
    backend: httpcore.AsyncNetworkBackend | None = None,
    ssl_context: ssl.SSLContext | None = None,
) -> FetchedFile:
    """Download *raw_url* under *limits* and return it if it is a PDF.

    Raises:
        ToolInputError: When the URL does not parse.
        ToolResultError: For every refusal; ``error`` says which.
    """
    url = check_url(raw_url)
    first_host = url.host
    pool = httpcore.AsyncConnectionPool(
        ssl_context=ssl_context if ssl_context is not None else ssl.create_default_context(),
        network_backend=backend if backend is not None else GuardedBackend(),
        max_connections=1,
        retries=0,
        http1=True,
        http2=False,
    )
    try:
        async with pool:
            with anyio.fail_after(limits.total_timeout):
                return await _follow(pool, url, limits, first_host)
    except TimeoutError as exc:
        log.info("url upload: download from %s timed out", first_host)
        raise ToolResultError(
            "download_timeout",
            f"The download did not finish within {limits.total_timeout:g} seconds.",
            host=first_host,
        ) from exc
    except BlockedAddressError as exc:
        log.warning("url upload: refused %s -> %s (not a public address)", exc.host, exc.address)
        raise ToolResultError(
            "blocked_address",
            "The URL points at a private, loopback, link-local or otherwise "
            "non-public address, which this server will not connect to.",
            host=exc.host,
            address=exc.address,
        ) from exc
    except httpcore.TimeoutException as exc:
        log.info("url upload: %s from %s", type(exc).__name__, first_host)
        raise ToolResultError(
            "download_timeout",
            "The site did not answer in time.",
            host=first_host,
            cause=type(exc).__name__,
        ) from exc
    except httpcore.ConnectError as exc:
        log.info("url upload: could not connect to %s", first_host)
        raise ToolResultError(
            "download_failed",
            "Could not connect to the site (DNS, TCP or TLS failed).",
            host=first_host,
            cause=str(exc) or type(exc).__name__,
        ) from exc
    except httpcore.ProtocolError as exc:
        log.info("url upload: protocol error from %s", first_host)
        raise ToolResultError(
            "download_failed",
            "The site sent a malformed HTTP response.",
            host=first_host,
            cause=type(exc).__name__,
        ) from exc


async def _follow(
    pool: httpcore.AsyncConnectionPool, url: httpx.URL, limits: FetchLimits, first_host: str
) -> FetchedFile:
    timeouts = {
        "connect": limits.connect_timeout,
        "read": limits.read_timeout,
        "write": limits.read_timeout,
        "pool": limits.connect_timeout,
    }
    redirects = 0
    while True:
        headers = [
            (b"Host", _host_header(url)),
            (b"User-Agent", _USER_AGENT),
            (b"Accept", b"application/pdf, */*;q=0.1"),
            (b"Accept-Encoding", b"identity"),
        ]
        async with pool.stream(
            b"GET", _request_target(url), headers=headers, extensions={"timeout": timeouts}
        ) as response:
            if response.status in _REDIRECT_STATUSES:
                redirects += 1
                url = _redirect_target(url, response, redirects, limits, first_host)
                continue
            if not 200 <= response.status < 300:
                raise ToolResultError(
                    "download_failed",
                    f"The site answered HTTP {response.status}.",
                    host=url.host,
                    status=response.status,
                )
            content = await _read_capped(response, limits.max_bytes, url.host)
            disposition = _header(response.headers, b"content-disposition")
            encoding = _header(response.headers, b"content-encoding")
            break

    if not content:
        raise ToolResultError("not_a_pdf", "The site returned an empty file.", host=url.host)
    if not is_pdf(content):
        context: dict[str, object] = {"host": url.host, "size_bytes": len(content)}
        if encoding and encoding.lower() != "identity":
            context["content_encoding"] = encoding
        raise ToolResultError(
            "not_a_pdf",
            "The downloaded file is not a PDF (no %PDF- header or no %%EOF marker). "
            "Only PDF files can be uploaded from a URL.",
            **context,
        )
    filename = safe_filename(url, disposition)
    log.info(
        "url upload: fetched %d bytes from %s (%d redirect(s), final host %s)",
        len(content),
        first_host,
        redirects,
        url.host,
    )
    return FetchedFile(content=content, filename=filename, host=url.host, redirects=redirects)


def _redirect_target(
    url: httpx.URL,
    response: httpcore.Response,
    redirects: int,
    limits: FetchLimits,
    first_host: str,
) -> httpx.URL:
    """Return where a redirect points, after checking it like the first URL."""
    location = _header(response.headers, b"location")
    if not location:
        raise ToolResultError(
            "download_failed",
            f"The site answered {response.status} without a Location.",
            host=url.host,
        )
    if redirects > limits.max_redirects:
        raise ToolResultError(
            "too_many_redirects",
            f"Gave up after {limits.max_redirects} redirects.",
            host=first_host,
        )
    try:
        return check_url(str(url.join(location)))
    except ToolResultError as exc:
        exc.payload["detail"] = "A redirect broke a URL rule: " + exc.payload["detail"]
        exc.payload["redirect"] = redirects
        raise
    except (ToolInputError, httpx.InvalidURL, ValueError) as exc:
        raise ToolResultError(
            "download_failed", "The site redirected to an invalid URL.", host=url.host
        ) from exc


async def _read_capped(response: httpcore.Response, max_bytes: int, host: str) -> bytes:
    declared = _header(response.headers, b"content-length")
    if declared is not None and declared.strip().isdigit() and int(declared) > max_bytes:
        raise ToolResultError(
            "file_too_large",
            f"The site says the file is {int(declared)} bytes; the limit is {max_bytes}.",
            host=host,
            size_bytes=int(declared),
            max_bytes=max_bytes,
        )
    chunks: list[bytes] = []
    received = 0
    async for chunk in response.aiter_stream():
        received += len(chunk)
        if received > max_bytes:
            raise ToolResultError(
                "file_too_large",
                f"The download passed the {max_bytes}-byte limit and was stopped.",
                host=host,
                max_bytes=max_bytes,
            )
        chunks.append(chunk)
    return b"".join(chunks)
