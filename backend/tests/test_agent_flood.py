"""Flood questions through the standard workflow: reader, plan, engine, answer.

The question reader and the router decide the operation; the executor passes
the flood flag to the analysis service; the fixed sentences quote the flood
measurements; and the unchanged grounding check accepts exactly those figures.
"""

from __future__ import annotations

import asyncio
from datetime import date

import pytest
from app.services.agent.grounding import DraftAnswer, validate_answer
from app.services.agent.interpretation import ClarificationRequiredError, interpret
from app.services.agent.schemas import AgentQuestionRequest
from app.services.analysis.schemas import (
    AnalysisRequest,
    AnalysisResult,
    FloodMapResult,
    Measurement,
)

from tests.test_standard_workflow import (
    S1,
    RecordingQueryExecution,
    standard_service,
)

TODAY = date(2026, 11, 30)
KERALA = "Map flooding in Kuttanad, Kerala between 28 July 2018 and 21 August 2018."
ASSAM = "How much area was flooded around Morigaon, Assam between 6 June 2022 and 18 June 2022?"
CORNERS = [[76.35, 9.5], [76.5, 9.5], [76.5, 9.3], [76.35, 9.3]]


class FloodEngine:
    """Returns what the flood engine would, for the dates it was given."""

    FLOODED = 41.2733
    PERMANENT = 12.0581

    def __init__(self) -> None:
        self.calls: list[AnalysisRequest] = []

    async def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        self.calls.append(request)
        sar = [w for w in request.execution.windows if w.modality == S1 and w.selected_scene_id]
        flood = None
        if request.include_flood_mapping and sar:
            pair = len(sar) == 2
            measurements = (
                [
                    Measurement(name="flood_flooded_area_km2", value=self.FLOODED, unit="km2"),
                    Measurement(name="flood_permanent_water_km2", value=self.PERMANENT, unit="km2"),
                    Measurement(name="flood_receded_area_km2", value=0.4127, unit="km2"),
                    Measurement(name="flood_analysed_area_km2", value=371.5, unit="km2"),
                    Measurement(name="flood_flooded_percent", value=11.11, unit="%"),
                    Measurement(name="flood_threshold_db", value=-16.4, unit="dB"),
                    Measurement(name="flood_paired_pixel_count", value=3715000.0, unit="pixels"),
                ]
                if pair
                else [
                    Measurement(name="water_area_km2", value=53.3314, unit="km2"),
                    Measurement(name="water_analysed_area_km2", value=371.5, unit="km2"),
                    Measurement(name="water_percent", value=14.36, unit="%"),
                    Measurement(name="water_threshold_db", value=-17.1, unit="dB"),
                    Measurement(name="water_valid_pixel_count", value=3715000.0, unit="pixels"),
                ]
            )
            flood = FloodMapResult(
                mode="pair" if pair else "single",
                first_scene_id=sar[0].selected_scene_id if pair else None,
                second_scene_id=sar[-1].selected_scene_id or "",
                threshold_db=-16.4 if pair else -17.1,
                threshold_method="automatic",
                pixel_area_m2=100.0,
                analysed_pixel_count=3715000,
                analysed_area_km2=371.5,
                water_area_km2=self.FLOODED + self.PERMANENT if pair else 53.3314,
                water_percent=14.36,
                permanent_water_km2=self.PERMANENT if pair else None,
                flooded_area_km2=self.FLOODED if pair else None,
                receded_area_km2=0.4127 if pair else None,
                flooded_percent=11.11 if pair else None,
                crs="EPSG:32643",
                transform=[10.0, 0.0, 534950.0, 0.0, -10.0, 1070280.0],
                corners_wgs84=CORNERS,
                measurements=measurements,
                warnings=["Water threshold: -16.4 dB, set automatically."],
            )
        return AnalysisResult(
            status="ok",
            task="visualize",
            answer="Retrieved.",
            windows_considered=[],
            measurements=list(flood.measurements) if flood else [],
            flood=flood,
        )


def run(question: str):
    service, query, analysis = standard_service(
        query=RecordingQueryExecution(), analysis=FloodEngine()
    )
    result = asyncio.run(service.answer(AgentQuestionRequest(question=question)))
    return result, query, analysis


# --------------------------------------------------------------------------- #
# Reading the question
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "question",
    [
        KERALA,
        ASSAM,
        "Show the flooded area in Kuttanad, Kerala before 28 July 2018 and after 21 August 2018",
        "Map the inundation around Kuttanad, Kerala between 28 July 2018 and 21 August 2018",
        "Which parts of Kuttanad, Kerala were waterlogged between 28 July 2018 and 21 August 2018?",
    ],
)
def test_a_flood_question_with_two_dates_is_a_radar_flood_map(question: str) -> None:
    reading = interpret(question, today=TODAY)
    assert reading.analyses == ("flood",)
    assert reading.comparison is True
    assert reading.modalities == [S1]
    assert [step.tool for step in reading.plan().steps] == ["execute_query", "flood_mapping"]


def test_one_date_is_the_water_extent_on_that_date() -> None:
    reading = interpret("Show flood water around Kuttanad, Kerala on 21 August 2018", today=TODAY)
    assert reading.analyses == ("flood",)
    assert reading.comparison is False
    assert len(reading.windows) == 1


def test_flooding_from_optical_imagery_is_refused_with_the_reason() -> None:
    with pytest.raises(ClarificationRequiredError) as raised:
        interpret("Map flooding around Kuttanad using Sentinel-2 in August 2018", today=TODAY)
    assert raised.value.clarification.reason == "conflicting_request"
    assert "radar" in raised.value.clarification.message


def test_flooding_beside_another_analysis_is_asked_about() -> None:
    with pytest.raises(ClarificationRequiredError) as raised:
        interpret("Map flooding and vegetation in Kuttanad in August 2018", today=TODAY)
    assert raised.value.clarification.reason == "analysis_ambiguous"


def test_a_flood_question_without_a_place_asks_for_one() -> None:
    with pytest.raises(ClarificationRequiredError) as raised:
        interpret("Map flooding between 28 July 2018 and 21 August 2018", today=TODAY)
    assert raised.value.clarification.reason == "location_missing"


# --------------------------------------------------------------------------- #
# The whole run
# --------------------------------------------------------------------------- #


def test_the_flood_flag_reaches_the_engine_with_two_radar_dates() -> None:
    result, query, analysis = run(KERALA)
    [request] = query.calls
    assert request.intent.modalities == [S1]
    assert request.intent.temporal_mode == "compare"
    [analysis_request] = analysis.calls
    assert analysis_request.include_flood_mapping
    assert not analysis_request.include_sar_backscatter
    assert result.status == "ok"


def test_the_answer_quotes_the_flood_figures_and_passes_grounding() -> None:
    result, _, _ = run(KERALA)
    assert result.status == "ok"
    assert result.answer is not None
    assert "The newly flooded area was 41.27 km²." in result.answer
    assert "Permanent water covered 12.06 km²." in result.answer
    assert "The water threshold was -16.4 dB." in result.answer
    assert result.trace.answer_validation is not None
    assert result.trace.answer_validation.numeric_grounding == "pass"


def test_the_water_extent_answer_passes_grounding() -> None:
    result, _, _ = run("Show flood water around Kuttanad, Kerala on 21 August 2018")
    assert result.status == "ok"
    assert result.answer is not None
    assert "Water covered 53.33 km²." in result.answer
    checks = result.trace.answer_validation
    assert checks is not None and checks.numeric_grounding == "pass"


@pytest.mark.parametrize(
    "claim",
    [
        "The newly flooded area was 52 km².",  # a number the engine never produced
        "The newly flooded area was 41.27 dB.",  # the right number in the wrong unit
        "Permanent water covered 41.27 km².",  # the flooded figure under another name
        "The newly flooded area caused by the dam was 41.27 km².",  # a cause
    ],
)
def test_grounding_refuses_a_flood_figure_it_cannot_trace(claim: str) -> None:
    result, _, _ = run(KERALA)
    evidence = result.evidence
    checks = validate_answer(DraftAnswer(summary=claim, evidence_refs=[]), evidence)
    assert checks.numeric_grounding == "fail", claim


def test_grounding_accepts_the_flood_figures_at_their_precision() -> None:
    result, _, _ = run(KERALA)
    claim = "The newly flooded area was 41.27 km². Permanent water covered 12.06 km²."
    ids = [i.id for i in result.evidence.items if i.id.startswith("flood.flood_")]
    checks = validate_answer(DraftAnswer(summary=claim, evidence_refs=ids), result.evidence)
    assert checks.numeric_grounding == "pass"



def test_a_flood_map_does_not_fetch_the_plain_radar_picture() -> None:
    steps = interpret(KERALA, today=TODAY).plan().steps
    assert steps[0].tool == "execute_query"
    assert steps[0].include_imagery is False  # type: ignore[union-attr]
    other = interpret(
        "Analyze SAR backscatter around Marina Beach, Chennai in January 2025", today=TODAY
    )
    assert other.plan().steps[0].include_imagery is True  # type: ignore[union-attr]
