"""Every API response carries the security headers, refusals included."""

from __future__ import annotations

from app.core.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient


def _client(**overrides: object) -> TestClient:
    return TestClient(create_app(Settings(**overrides)))


def test_api_responses_carry_the_security_headers() -> None:
    response = _client().get("/health")

    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["content-security-policy"] == (
        "default-src 'none'; frame-ancestors 'none'"
    )
    assert "x-request-id" in response.headers


def test_a_refusal_carries_them_too() -> None:
    response = _client().post("/api/v1/query/agent", content=b"{not json")

    assert response.status_code == 422
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


def test_the_documentation_page_is_not_given_the_api_policy() -> None:
    # Its viewer loads from a CDN; the API's policy would leave it blank.
    response = _client().get("/docs")

    assert response.status_code == 200
    assert "content-security-policy" not in response.headers
    assert response.headers["x-content-type-options"] == "nosniff"


def test_hsts_only_in_production() -> None:
    assert "strict-transport-security" not in _client().get("/health").headers

    production = _client(
        environment="production",
        cors_origins=["https://satquery.example.com"],
        trusted_asset_hosts=["sentinel-cogs.s3.us-west-2.amazonaws.com"],
    ).get("/health")
    assert production.headers["strict-transport-security"] == (
        "max-age=31536000; includeSubDomains"
    )
