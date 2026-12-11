"""Safe fetching for the manual "paste a link" feature.

This is deliberately strict: only http(s), only ports 80/443, and every
resolved address must be public. That blocks the usual SSRF paths
(127.0.0.1, 169.254.169.254, 10/8, ::1, .internal). It is best-effort DNS
pinning: the hostname is resolved for validation and again by the HTTP client,
so a rebound DNS answer is a residual risk, documented in the README.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx

from .providers import clean_html

MAX_BYTES = 2_000_000
MAX_REDIRECTS = 3
USER_AGENT = "InternShield/1.0 (+manual listing check; contact: sanakasai007@gmail.com)"


class UnsafeURLError(ValueError):
    pass


_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_SIX_TO_FOUR = ipaddress.ip_network("2002::/16")


def is_blocked_ip(raw: str) -> bool:
    """True for private/loopback/link-local/reserved addresses.

    IPv6 networks that embed an IPv4 address are decoded first: this machine
    (and many mobile networks) reach the public internet through NAT64, so
    rejecting 64:ff9b:: wholesale would block every legitimate site.
    """
    ip = ipaddress.ip_address(raw)
    if ip.version == 6:
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif ip in _NAT64:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        elif ip in _SIX_TO_FOUR:
            ip = ipaddress.IPv4Address((int(ip) >> 80) & 0xFFFFFFFF)
        else:
            return (
                ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_multicast or ip.is_reserved or ip.is_unspecified
            )
    return (
        ip.is_private or ip.is_loopback or ip.is_link_local
        or ip.is_multicast or ip.is_reserved or ip.is_unspecified
    )


def validate_public_url(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise UnsafeURLError("Only http:// and https:// links are supported.")
    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs with embedded credentials are not allowed.")
    host = parsed.hostname
    if not host:
        raise UnsafeURLError("The link has no hostname.")
    lowered = host.lower().rstrip(".")
    if lowered in ("localhost",) or lowered.endswith((".local", ".internal", ".home.arpa")):
        raise UnsafeURLError("Private hostnames are not allowed.")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port not in (80, 443):
        raise UnsafeURLError("Only ports 80 and 443 are allowed.")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"Could not resolve {host}.") from exc
    if not infos:
        raise UnsafeURLError(f"Could not resolve {host}.")
    for info in infos:
        if is_blocked_ip(info[4][0]):
            raise UnsafeURLError("The link resolves to a private or reserved address.")
    return url, host, port


async def fetch_page_text(url: str) -> tuple[str, str]:
    current = url
    async with httpx.AsyncClient(
        timeout=12.0, headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain"}
    ) as client:
        for _ in range(MAX_REDIRECTS + 1):
            current, _, _ = validate_public_url(current)
            resp = await client.get(current, follow_redirects=False)
            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("location")
                if not location:
                    raise UnsafeURLError("Redirect without a destination.")
                current = urljoin(current, location)
                continue
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            if ctype and not (ctype.startswith("text/html") or ctype.startswith("text/plain")):
                raise UnsafeURLError(f"Unsupported content type: {ctype.split(';')[0]}")
            if len(resp.content) > MAX_BYTES:
                raise UnsafeURLError("Page is larger than 2 MB.")
            text = clean_html(resp.text)
            if len(text) < 80:
                raise UnsafeURLError("Could not extract enough text from that page.")
            return text, str(resp.url)
    raise UnsafeURLError("Too many redirects.")
