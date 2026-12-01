"""Live progress: the reporter, the stages a real run reports, and the stream.

``/agent/stream`` is ``/agent`` with the stages reported as they happen. The
result event must be exactly the body ``/agent`` returns, the admission rules
must be the same ones, and a failure after the status line has gone out must
still arrive in the one error envelope.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from app.api.routes import query as query_route
from app.api.routes.query import get_agent_service
from app.core.config import Settings, get_settings
from app.core.errors import UpstreamServiceError
from app.core.observability import Progress, progress_to, report_progress, tracked
from app.main import create_app
from app.services.agent.schemas import AgentQuestionRequest, AgentResult
from fastapi.testclient import TestClient

from tests.test_agent_api import QUESTION, make_result
from tests.test_standard_workflow import (
    RecordingGeocodingQueryService,
    real_execution,
    standard_service,
)

STREAM_URL = "/api/v1/query/agent/stream"
AGENT_URL = "/api/v1/query/agent"


def parse(body: str) -> list[tuple[str, Any]]:
    """The stream as (event, data) pairs; keep-alive comments are dropped."""

    events = []
    for block in body.split("\n\n"):
        lines = [line for line in block.splitlines() if not line.startswith(":")]
        if not lines:
            continue
        name = next(line[7:] for line in lines if line.startswith("event: "))
        data = next(line[6:] for line in lines if line.startswith("data: "))
        events.append((name, json.loads(data)))
    return events


# --------------------------------------------------------------------------- #
# The reporter
# --------------------------------------------------------------------------- #


def test_with_no_listener_a_report_does_nothing() -> None:
    report_progress("question", "Reading the question")  # must not raise


def test_a_listener_receives_each_report_in_order() -> None:
    seen: list[Progress] = []
    with progress_to(seen.append):
        report_progress("location", "Located Kuttanad")
        report_progress("measurement", "Reading tiles", done=2, total=9)
    report_progress("answer", "after the listener is gone")
    assert [p.as_dict() for p in seen] == [
        {
            "stage": "location", "message": "Located Kuttanad",
            "done": None, "total": None, "bbox": None,
        },
        {
            "stage": "measurement", "message": "Reading tiles",
            "done": 2, "total": 9, "bbox": None,
        },
    ]


def test_a_broken_listener_never_fails_the_run() -> None:
    def broken(_: Progress) -> None:
        raise RuntimeError("listener gone")

    with progress_to(broken):
        report_progress("scenes", "Searching")  # must not raise


def test_tiles_are_counted_from_zero_to_all() -> None:
    seen: list[Progress] = []
    with progress_to(seen.append):
        assert list(tracked(["a", "b", "c"], "Reading tiles")) == ["a", "b", "c"]
    assert [(p.done, p.total) for p in seen] == [(0, 3), (1, 3), (2, 3), (3, 3)]


def test_one_tile_is_not_counted() -> None:
    seen: list[Progress] = []
    with progress_to(seen.append):
        assert list(tracked(["only"], "Reading tiles")) == ["only"]
    assert seen == []


# --------------------------------------------------------------------------- #
# What a real run reports
# --------------------------------------------------------------------------- #


def test_a_real_run_reports_its_stages_in_order() -> None:
    """The real planner, query execution and report, with the geocoder and
    the catalog substituted: every stage the reader sees comes from code that
    actually ran."""

    service, _, _ = standard_service(query=real_execution(RecordingGeocodingQueryService()))
    seen: list[Progress] = []

    async def run() -> AgentResult:
        with progress_to(seen.append):
            return await service.answer(
                AgentQuestionRequest(
                    question="What is the NDWI of Marina Beach, Chennai in January 2025?"
                )
            )

    result = asyncio.run(run())
    assert result.status == "ok"
    stages = [p.stage for p in seen]
    # Each stage appears, and they appear in the order the run moves through.
    order = ["question", "location", "scenes", "answer"]
    firsts = [stages.index(s) for s in order]
    assert firsts == sorted(firsts), stages
    messages = [p.message for p in seen]
    assert "Finding Marina Beach, Chennai" in messages
    [located] = [p for p in seen if p.message.startswith("Located")]
    assert located.bbox is not None and len(located.bbox) == 4
    assert "Searching Sentinel-2 scenes, 1 Jan 2025 to 31 Jan 2025" in messages
    assert any(m.startswith("0 Sentinel-2 scenes found") for m in messages)
    assert messages[-1] == "Checking every figure against the evidence"


# --------------------------------------------------------------------------- #
# The stream
# --------------------------------------------------------------------------- #


class ReportingService:
    """Reports two stages, then answers - or fails, as told."""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[Any] = []
        self.slots_free_during_run: int | None = None
        self.app: Any = None

    async def answer(self, request: Any) -> AgentResult:
        self.calls.append(request)
        if self.app is not None:
            self.slots_free_during_run = self.app.state.limits.workflows._semaphore._value
        report_progress("location", "Located Marina Beach")
        await asyncio.sleep(0)
        report_progress("measurement", "Reading image tiles", done=1, total=4)
        if self.error is not None:
            raise self.error
        return make_result()


def stream_client(service: Any) -> tuple[TestClient, Any]:
    app = create_app()
    app.dependency_overrides[get_agent_service] = lambda: service
    service.app = app
    return TestClient(app, raise_server_exceptions=False), app


def test_the_stream_reports_progress_then_the_result() -> None:
    client, _ = stream_client(ReportingService())
    response = client.post(STREAM_URL, json={"question": QUESTION})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"].startswith("no-cache")
    events = parse(response.text)
    assert [name for name, _ in events] == ["progress", "progress", "result"]
    assert events[0][1]["message"] == "Located Marina Beach"
    assert events[1][1] == {
        "stage": "measurement", "message": "Reading image tiles",
        "done": 1, "total": 4, "bbox": None,
    }


def test_the_result_event_is_exactly_what_agent_returns() -> None:
    client, _ = stream_client(ReportingService())
    streamed = parse(client.post(STREAM_URL, json={"question": QUESTION}).text)[-1][1]
    plain = client.post(AGENT_URL, json={"question": QUESTION}).json()
    assert streamed == plain
    AgentResult.model_validate(streamed)


def test_a_failure_during_the_run_is_an_error_event_in_the_one_envelope() -> None:
    service = ReportingService(error=UpstreamServiceError("The catalog did not answer."))
    client, _ = stream_client(service)
    events = parse(client.post(STREAM_URL, json={"question": QUESTION}).text)
    assert events[-1] == (
        "error",
        {"error": {"code": "upstream_error", "message": "The catalog did not answer."}},
    )
    # What had been reported before the failure was still delivered.
    assert [name for name, _ in events[:-1]] == ["progress", "progress"]


def test_an_unexpected_fault_says_nothing_about_its_internals() -> None:
    client, _ = stream_client(ReportingService(error=RuntimeError("secret path /etc/x")))
    events = parse(client.post(STREAM_URL, json={"question": QUESTION}).text)
    assert events[-1] == (
        "error",
        {"error": {"code": "internal_error", "message": "An unexpected error occurred."}},
    )
    assert "secret" not in json.dumps(events)


def test_the_run_holds_a_workflow_slot_while_it_streams() -> None:
    service = ReportingService()
    client, app = stream_client(service)
    free_before = app.state.limits.workflows._semaphore._value
    client.post(STREAM_URL, json={"question": QUESTION})
    assert service.slots_free_during_run == free_before - 1
    assert app.state.limits.workflows._semaphore._value == free_before


def test_a_malformed_body_is_refused_before_any_stream() -> None:
    client, _ = stream_client(ReportingService())
    response = client.post(STREAM_URL, json={"question": ""})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_a_refused_ai_selection_is_a_plain_403(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[Any] = []
    monkeypatch.setattr(
        query_route, "build_agent_service", lambda *a, **k: built.append(a) or None
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(  # type: ignore[call-arg]
        _env_file=None, client_ai_selection=False
    )
    monkeypatch.setattr(
        query_route,
        "get_settings",
        lambda: Settings(_env_file=None, client_ai_selection=False),  # type: ignore[call-arg]
    )
    service = ReportingService()
    app.dependency_overrides[get_agent_service] = lambda: service
    response = TestClient(app).post(STREAM_URL, json={"question": QUESTION, "provider": "gemini"})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "ai_selection_disabled"
    assert built == [] and service.calls == []
