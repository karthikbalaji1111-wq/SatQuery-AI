"""Structured query endpoints: NL intent parsing and plan resolution."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from functools import lru_cache

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.core.config import get_settings
from app.core.errors import AiSelectionDisabledError, AppError
from app.core.limits import rate_limited, within_budget, workflow_slot
from app.core.logging import get_logger
from app.core.observability import Progress, progress_to, workflow
from app.services.agent.executor import AgentExecutor
from app.services.agent.intent_model import load_intent_classifier
from app.services.agent.providers.factory import (
    get_agent_providers,
    get_intent_parser,
    get_visual_analyst,
)
from app.services.agent.schemas import AgentQuestionRequest, AgentResult
from app.services.agent.service import AgentService
from app.services.agent.standard import (
    STANDARD_INTERPRETER,
    StandardIntentParser,
    StandardPlanner,
    StandardReport,
)
from app.services.agent.visual import VisualAnalyst
from app.services.ai import AiService, ParsePromptRequest
from app.services.analysis import AnalysisRequest, AnalysisResult, AnalysisService
from app.services.analysis.cache import AnalysisCache
from app.services.query import (
    QueryExecutionRequest,
    QueryExecutionResult,
    QueryExecutionService,
    QueryService,
    ResolvedQueryPlan,
    SatQueryIntent,
)
from app.services.satellite import ImageryService, SatelliteService
from app.services.satellite.cache import ModelCache
from app.services.satellite.schemas import ImageryResponse, SceneSearchResponse

router = APIRouter()
logger = get_logger(__name__)


def require_client_ai_selection() -> None:
    """Refuse a caller-chosen AI provider where this deployment forbids it.

    Checked before any provider object is built, so a refused request never
    constructs a client, reads a credential or contacts a provider.
    """

    if not get_settings().client_ai_selection_enabled:
        raise AiSelectionDisabledError(
            "This deployment answers with the standard workflow only. "
            "Ask again without choosing an AI model."
        )


def get_query_service() -> QueryService:
    """Provider for :class:`QueryService`; overridden in tests."""

    return QueryService()


def get_ai_service() -> AiService:
    """Production provider for :class:`AiService` - the standard parser.

    Overridden in tests to inject ``MockIntentParser`` or a fake parser.

    A prompt that names no provider is parsed deterministically, with no model
    and no credential: the same interpretation the standard agent workflow
    uses, returned as an intent. An AI provider parses only when the request
    names one (see :func:`parse_intent`), through the same factory the agent
    path uses - one selection mechanism, and never a fallback between them.
    """

    return AiService(parser=StandardIntentParser(classifier=load_intent_classifier()))


def get_query_execution_service() -> QueryExecutionService:
    """Provider for :class:`QueryExecutionService`; overridden in tests.

    Composes the real ``QueryService``, ``SatelliteService`` and
    ``ImageryService``. Cheap to construct; performs no network at
    import/startup time.
    """

    return execution_service()


@lru_cache(maxsize=1)
def shared_search_cache() -> ModelCache[SceneSearchResponse]:
    """One catalog-answer cache per process, shared by every route."""

    return ModelCache(max_entries=get_settings().scene_search_cache_entries)


@lru_cache(maxsize=1)
def shared_preview_cache() -> ModelCache[ImageryResponse]:
    """One scene-preview cache per process, shared by every route."""

    return ModelCache(max_entries=get_settings().preview_cache_entries)


def execution_service() -> QueryExecutionService:
    """Discovery and previews over the process's shared caches."""

    return QueryExecutionService(
        satellite_service=SatelliteService(cache=shared_search_cache()),
        imagery_service=ImageryService(preview_cache=shared_preview_cache()),
    )


@lru_cache(maxsize=1)
def shared_analysis_cache() -> AnalysisCache:
    """One result cache per process, shared by every route that analyses."""

    return AnalysisCache(max_entries=get_settings().analysis_cache_entries)


def get_analysis_service() -> AnalysisService:
    """Provider for :class:`AnalysisService`; overridden in tests.

    The service reads bands through its default ``ImageryService``; it is
    cheap to construct and performs no I/O until an analysis asks for one.
    """

    return AnalysisService(cache=shared_analysis_cache())


def build_agent_service(
    provider: str | None = None, model: str | None = None
) -> AgentService:
    """Provider for :class:`AgentService`; overridden in tests.

    Composition lives here rather than inside the service: this is the only
    place that names concrete providers, which is what keeps ``AgentService``
    itself free of any SDK.

    All three AI roles come from ONE provider bundle, so selecting a provider
    swaps the entire reasoning path - planning, seeing and describing - not one
    step of it. The deterministic services below are constructed identically
    whichever provider is chosen: discovery, retrieval, the raster path and the
    analyses are shared, and provider selection cannot reach them.
    """

    providers = get_agent_providers(provider=provider, model=model)
    return AgentService(
        planner=providers.planner,
        executor=AgentExecutor(
            query_execution_service=execution_service(),
            analysis_service=AnalysisService(cache=shared_analysis_cache()),
            # The visual analyst is the WITNESS - it observes the retrieved
            # image. Injected here, beside the other roles, so the executor
            # stays free of any SDK and never learns which provider answered.
            visual_analyst=providers.visual_analyst,
        ),
        synthesizer=providers.synthesizer,
    )


def configured_visual_analyst() -> VisualAnalyst | None:
    """The deployment's own visual analyst, or ``None`` when there is none.

    Describing a picture is the one step no fixed rule can do. A question that
    ASKS what an image shows uses the model this deployment is configured
    with - and only that step, only for that question. With no provider
    configured the answer is ``None``: the image is still retrieved and the
    result says plainly that no model could describe it. Never a fallback to
    another provider, never a failure of the standard workflow.
    """

    try:
        return get_visual_analyst()
    except AppError:
        return None


def build_standard_agent_service() -> AgentService:
    """The provider-independent workflow: no model, no credential.

    The planner and the report are deterministic; the executor is the SAME
    executor, over the same deterministic services, that every AI provider
    uses. Interpretation, measurement and every sentence stay model-free. The
    only model a standard run can reach is the deployment's configured visual
    analyst, and only for a question that asks what the image shows.
    """

    return AgentService(
        # The local intent model, loaded once per process; None -> rules only.
        planner=StandardPlanner(classifier=load_intent_classifier()),
        executor=AgentExecutor(
            query_execution_service=execution_service(),
            analysis_service=AnalysisService(cache=shared_analysis_cache()),
            visual_analyst=configured_visual_analyst(),
        ),
        synthesizer=StandardReport(),
    )


def get_agent_service() -> AgentService:
    """Provider for :class:`AgentService`; overridden in tests.

    The standard workflow, always constructible. A question that names no AI
    provider is answered by it, so a supported question never waits on - or
    fails for want of - a language model. AI is opted into per request.
    """

    return build_standard_agent_service()


@router.post(
    "/parse",
    response_model=SatQueryIntent,
    # One provider call, which may be metered.
    dependencies=[Depends(rate_limited), Depends(workflow_slot)],
)
async def parse_intent(
    request: ParsePromptRequest,
    http_request: Request,
    service: AiService = Depends(get_ai_service),
) -> SatQueryIntent:
    """Convert a natural-language request into a structured ``SatQueryIntent``.

    This endpoint ONLY parses text into an intent. It does not geocode, build a
    plan, call STAC or retrieve imagery. With no ``provider`` it performs no AI
    inference either: the standard parser answers, and a prompt it cannot map
    is a 422 ``clarification_required`` naming what is missing. A named
    provider parses with that provider and no other."""

    if request.provider is not None:
        require_client_ai_selection()
        service = AiService(parser=get_intent_parser(provider=request.provider))
    return await within_budget(http_request, service.parse_intent(request.prompt))


@router.post(
    "/build-plan",
    response_model=ResolvedQueryPlan,
    # Geocoding only; the geocoder has its own application-wide budget.
    dependencies=[Depends(rate_limited)],
)
async def build_plan(
    intent: SatQueryIntent,
    service: QueryService = Depends(get_query_service),
) -> ResolvedQueryPlan:
    """Validate a query intent and ground its location to a bounding box via
    the Geospatial Service.

    This endpoint performs no STAC discovery, no imagery retrieval, and no
    LLM/AI inference - only validation and location resolution."""

    return await service.build_plan(intent)


@router.post(
    "/execute",
    response_model=QueryExecutionResult,
    dependencies=[Depends(rate_limited), Depends(workflow_slot)],
)
async def execute_query(
    request: QueryExecutionRequest,
    http_request: Request,
    service: QueryExecutionService = Depends(get_query_execution_service),
) -> QueryExecutionResult:
    """Execute a validated ``SatQueryIntent`` end to end.

    Grounds the location via the Geospatial Service, runs discovery once per
    requested modality and temporal window (Sentinel-2 L2A from Earth Search,
    Sentinel-1 RTC from Planetary Computer), deterministically selects one
    scene per window, and - when ``include_imagery`` is set - retrieves one
    bounded display window for each selected scene. One window's failure is
    recorded against that window; the run fails only when none succeeded. No
    LLM/AI inference happens here."""

    return await within_budget(http_request, service.execute(request))


@router.post(
    "/analyze",
    response_model=AnalysisResult,
    dependencies=[Depends(rate_limited), Depends(workflow_slot)],
)
async def analyze_query(
    request: AnalysisRequest,
    http_request: Request,
    service: AnalysisService = Depends(get_analysis_service),
) -> AnalysisResult:
    """Interpret an already-computed ``QueryExecutionResult``.

    Returns the analysis status, the task derived from
    ``execution.plan.intent.task``, a deterministic answer, slim per-window
    traceability, and warnings. A task with no engine yet is reported as
    ``status="not_implemented"`` in a 200 body rather than as an error.

    It performs no scene discovery and no LLM/VLM inference. The opt-in
    analyses (``include_ndwi``, ``indices``,
    ``include_temporal_ndwi``, ``include_sar_backscatter``) DO read bands:
    native-resolution windowed reads of the scenes the submitted execution
    selected, after the execution's internal consistency, the scene, pixel
    quality, radiometry and grids have been validated."""

    return await within_budget(http_request, service.analyze(request))


@router.post(
    "/agent",
    response_model=AgentResult,
    # The most expensive route in the system: planning, discovery, raster
    # reads, a visual call and synthesis, all inside one HTTP request.
    dependencies=[Depends(rate_limited), Depends(workflow_slot)],
)
async def answer_question(
    request: AgentQuestionRequest,
    http_request: Request,
    service: AgentService = Depends(get_agent_service),
) -> AgentResult:
    """Answer a free-form question by planning, executing and describing.

    The STANDARD workflow (no ``provider``/``model``) reads the question with
    deterministic rules and the local intent classifier; an AI provider does so
    only when the request names one and the deployment allows that. Either way
    the plan is validated against a closed tool set, executed through the same
    services the manual endpoints use, and the answer is validated against the
    evidence before it is returned.

    Every agent outcome is a 200, including the failures. ``planner_unavailable``,
    ``synthesis_unavailable`` and ``answer_withheld`` all carry whatever
    deterministic evidence was established, because that evidence is the
    product and the prose is only a presentation of it - converting those into
    a 5xx would discard the useful half of the response. Genuine faults still
    surface through the existing error handlers.

    This endpoint is an HTTP adapter only. It performs no orchestration, no tool
    execution, no grounding and no model call of its own - ``AgentService`` owns
    all of that.

    A request that names neither a ``provider`` nor a ``model`` runs the
    STANDARD workflow: deterministic interpretation, the same tools, a fixed
    sentence per measured value, the same grounding. No model is called and no
    credential is needed; a question outside the supported set returns
    ``needs_clarification`` instead of a guess.

    Naming a ``provider`` or a ``model`` opts that run into AI interpretation
    with that backend. It changes nothing else: the same deterministic tools,
    the same grounding and the same evidence shape. A model that cannot accept
    an image is refused before the request is made rather than being asked to
    describe a picture it never received."""

    # One correlated scope for the whole run. Every line any layer emits while
    # it is open carries the same id, which is what makes an interleaved log
    # readable - and the interpreter is recorded here because this is the only
    # layer that knows which one was selected.
    explicit = request.provider is not None or request.model is not None
    with workflow(
        "agent",
        provider=request.provider or ("configured-default" if explicit else STANDARD_INTERPRETER),
        model=request.model or ("configured-default" if explicit else "none"),
    ):
        if explicit:
            # AI was asked for by name; only then is a provider built - and
            # only where this deployment lets a caller make that choice.
            require_client_ai_selection()
            service = build_agent_service(request.provider, request.model)
        return await within_budget(http_request, service.answer(request))


#: How often an idle stream sends a comment line. A proxy or a load balancer
#: closes a connection that has said nothing for a while (Render's is about a
#: minute), and a large flood map can spend longer than that on one tile.
KEEPALIVE_SECONDS = 15.0


def _event(name: str, data: object) -> str:
    """One server-sent event. JSON on a single line, so no field can split it."""

    return f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


@router.post(
    "/agent/stream",
    # Exactly the admission rules of ``/agent``. The workflow slot is a
    # dependency with ``yield``, which FastAPI releases after the response has
    # been sent - for a stream, after its last event - so a streamed run holds
    # its slot as long as a plain one does.
    dependencies=[Depends(rate_limited), Depends(workflow_slot)],
    response_class=StreamingResponse,
    responses={
        200: {
            "description": (
                "A text/event-stream: `progress` events while the run works, "
                "then one `result` event (the AgentResult) or one `error` event "
                "(the usual error envelope)."
            ),
            "content": {"text/event-stream": {}},
        }
    },
)
async def answer_question_stream(
    request: AgentQuestionRequest,
    http_request: Request,
    service: AgentService = Depends(get_agent_service),
) -> StreamingResponse:
    """``/agent``, reported as it goes.

    The same run - same service, same plan, same tools, same grounding, same
    result - with each stage reported while it happens: the place resolved,
    the scenes found, the tile being read, the answer being checked. The
    result event carries exactly the body ``/agent`` would have returned.

    A request refused before the run starts (a disallowed AI selection, a
    full service, too many requests, a malformed body) is refused with its
    usual status and JSON error, never as a stream. A failure during the run
    arrives as an ``error`` event, because the status line has been sent.
    """

    explicit = request.provider is not None or request.model is not None
    if explicit:
        require_client_ai_selection()
        service = build_agent_service(request.provider, request.model)

    queue: asyncio.Queue[Progress] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def sink(progress: Progress) -> None:
        # Thread-safe: a report may come from a raster read in a worker thread.
        loop.call_soon_threadsafe(queue.put_nowait, progress)

    async def run() -> AgentResult:
        with (
            workflow(
                "agent",
                provider=request.provider
                or ("configured-default" if explicit else STANDARD_INTERPRETER),
                model=request.model or ("configured-default" if explicit else "none"),
                streamed=True,
            ),
            progress_to(sink),
        ):
            return await within_budget(http_request, service.answer(request))

    async def events() -> AsyncIterator[str]:
        task = asyncio.create_task(run())
        getter: asyncio.Task[Progress] | None = None
        try:
            while True:
                if getter is None:
                    getter = asyncio.ensure_future(queue.get())
                done, _ = await asyncio.wait(
                    {getter, task},
                    timeout=KEEPALIVE_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if getter in done:
                    yield _event("progress", getter.result().as_dict())
                    getter = None
                elif task in done:
                    break
                else:
                    yield ": keep-alive\n\n"
            getter.cancel()
            await asyncio.sleep(0)  # let reports scheduled from threads land
            while not queue.empty():
                yield _event("progress", queue.get_nowait().as_dict())

            try:
                result = task.result()
            except AppError as exc:
                logger.warning("Streamed run failed [%s]: %s", exc.code, exc.message)
                yield _event(
                    "error",
                    {"error": {"code": exc.code, "message": exc.message}},
                )
                return
            except Exception:
                logger.exception("Streamed run failed unexpectedly")
                yield _event(
                    "error",
                    {
                        "error": {
                            "code": "internal_error",
                            "message": "An unexpected error occurred.",
                        }
                    },
                )
                return
            yield _event("result", result.model_dump(mode="json"))
        finally:
            # A client that disconnected stops the run: nobody is left to read
            # its result, and its slot is wanted.
            if getter is not None:
                getter.cancel()
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            # Stop a buffering proxy from holding events back until the end.
            "X-Accel-Buffering": "no",
        },
    )
