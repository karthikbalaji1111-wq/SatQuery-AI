"""Security headers on every API response.

The API answers JSON to a browser application on another origin, so it never
needs to be framed, sniffed or to send a referrer. A strict Content-Security-
Policy is added to everything except the interactive documentation, which
loads its viewer from a CDN. HSTS is sent only in production, where the
service is reached over HTTPS.

Pure ASGI, like the telemetry middleware: it adds headers to the response
start message and does nothing else.
"""

from __future__ import annotations

from starlette.types import ASGIApp, Message, Receive, Scope, Send

_ALWAYS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"cross-origin"),
)

_API_CSP = (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'")

_HSTS = (b"strict-transport-security", b"max-age=31536000; includeSubDomains")

#: Paths that render a page from a CDN and so must not get the API's policy.
_DOCUMENTATION = ("/docs", "/redoc", "/openapi.json")


class SecurityHeadersMiddleware:
    """Add the security headers to every HTTP response."""

    def __init__(self, app: ASGIApp, *, hsts: bool) -> None:
        self.app = app
        self.hsts = hsts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        extra = list(_ALWAYS)
        if not path.startswith(_DOCUMENTATION):
            extra.append(_API_CSP)
        if self.hsts:
            extra.append(_HSTS)

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _ in headers}
                headers.extend(pair for pair in extra if pair[0] not in present)
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)
