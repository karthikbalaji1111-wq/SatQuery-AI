"""The tool allowlist: which capabilities a planner is permitted to select.

This is an explicit capability allowlist, deliberately not a plugin system.
There is no dynamic import, no reflection, no entry-point scanning and no
handler callable anywhere in this module. A tool name maps to an **inert
descriptor** describing what kind of operation it is; :mod:`executor` decides
what to do with that, and only the executor holds service handles.

The security property is narrow and absolute: **a model-controlled string can
never reach Python execution.** The worst an unrecognised name can do is fail
to resolve.

Registering a name here is the deliberate act of granting a language model
access to a capability. Two capabilities that exist in the system are
deliberately absent:

* ``retrieve_imagery`` - imagery is a *parameter* on ``execute_query``. The
  model never receives the image, so fetching one is a UI-directed action
  rather than a tool the model reasons with.
* ``compatibility_report`` - already produced automatically inside the temporal
  analysis and attached to its result. A separate tool would duplicate a code
  path and let a planner request it where no pair exists.
``rs_model_analysis`` was reserved here through Phase 15-17 and is now
registered (Phase 18.1). It is the one tool whose output is NOT deterministic,
so it is marked ``operation="visual"`` rather than ``"analysis"``: it never
reaches ``AnalysisRequest``, and its result is an attributed model observation
that can never authorise a numeric claim.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from app.core.errors import InvalidInputError
from app.services.agent.schemas import ToolName

#: ``discovery`` runs the query-execution pipeline; ``analysis`` interprets its
#: result. The distinction is what lets the executor coalesce every analysis
#: tool into a single ``AnalysisService.analyze`` call.
ToolOperation = Literal["discovery", "analysis", "visual"]

#: The ``AnalysisRequest`` flag an analysis tool maps to. Declared here so the
#: executor reads the mapping rather than hardcoding a second copy of it.
AnalysisFlag = Literal[
    "include_ndwi", "include_temporal_ndwi", "include_sar_backscatter", "include_flood_mapping"
]


@dataclass(frozen=True)
class ToolSpec:
    """An inert description of one permitted capability.

    Deliberately holds no callable, no service handle and no import path - only
    data. A test asserts that every field is non-callable, which is what makes
    "the registry cannot execute anything" a checked property rather than a
    claim.
    """

    name: ToolName
    operation: ToolOperation
    #: ``None`` for the discovery operation; the flag to set for analysis tools.
    analysis_flag: AnalysisFlag | None
    description: str


_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="execute_query",
        operation="discovery",
        analysis_flag=None,
        description=(
            "Ground the location, discover Sentinel-1/Sentinel-2 scenes per "
            "temporal window, select one scene per window deterministically, "
            "and optionally retrieve bounded display imagery."
        ),
    ),
    ToolSpec(
        name="spectral_indices",
        operation="analysis",
        # Carries a parameter rather than a flag, so the executor reads its
        # requested indices directly.
        analysis_flag=None,
        description=(
            "Sentinel-2 spectral index statistics for the discovered scene. "
            "Choose any of: ndvi (vegetation-like response), ndwi (water-like "
            "response), ndbi (built-up or bare response). Each is a normalised "
            "difference on raw digital numbers. Index statistics only - none of "
            "them is a validated land-cover classification. NDBI uses a 20 m "
            "band, so it resolves no finer than 20 m."
        ),
    ),
    ToolSpec(
        name="sar_backscatter_statistics",
        operation="analysis",
        analysis_flag="include_sar_backscatter",
        description=(
            "Sentinel-1 RTC VV and VH gamma-naught backscatter statistics in dB "
            "over positive valid native pixels, with a paired VV-minus-VH difference "
            "when both grids agree. Provider-calibrated data, no land-cover classification."
        ),
    ),
    ToolSpec(
        name="ndwi_statistics",
        operation="analysis",
        analysis_flag="include_ndwi",
        description=(
            "Single-scene Sentinel-2 NDWI statistics at native 10 m resolution, "
            "computed on raw digital numbers. Index statistics only - not a "
            "validated water or flood classification."
        ),
    ),
    ToolSpec(
        name="temporal_ndwi_statistics",
        operation="analysis",
        analysis_flag="include_temporal_ndwi",
        description=(
            "Temporal NDWI Statistics for one deterministic Sentinel-2 pair, "
            "each observation indexed independently and reported with its "
            "compatibility report. No pixels are compared and nothing is "
            "co-registered."
        ),
    ),
    ToolSpec(
        name="flood_mapping",
        operation="analysis",
        analysis_flag="include_flood_mapping",
        description=(
            "Radar water mapping from Sentinel-1 RTC VV backscatter: water extent "
            "in km2 for one date, or a flood map for two dates (permanent water, "
            "newly flooded and receded area in km2). Speckle-filtered, with an "
            "automatic water threshold. A radar water-extent estimate, not a "
            "validated flood map."
        ),
    ),
    ToolSpec(
        name="rs_model_analysis",
        operation="visual",
        analysis_flag=None,
        description=(
            "Ask one question about the Sentinel-2 true-colour image the "
            "preceding execute_query already retrieved, and report what a "
            "vision-language model observes. The answer is an ATTRIBUTED model "
            "observation, not a measurement: it is never mechanically "
            "validated, and it can never authorise a numeric claim. The server "
            "chooses the image; this tool takes a question and nothing else."
        ),
    ),
)

#: The allowlist. Read-only at runtime: a ``MappingProxyType`` cannot be
#: assigned into, so no code path can widen the model's capabilities.
TOOL_REGISTRY: Mapping[ToolName, ToolSpec] = MappingProxyType(
    {spec.name: spec for spec in _SPECS}
)

#: The permitted names, for membership checks and error messages.
REGISTERED_TOOLS: frozenset[str] = frozenset(TOOL_REGISTRY)


def is_registered(name: Any) -> bool:
    """Whether ``name`` is a permitted tool. Total: any input is safe to pass."""

    return isinstance(name, str) and name in TOOL_REGISTRY


def resolve_tool(name: Any) -> ToolSpec:
    """Return the descriptor for ``name``, or refuse.

    A plain dictionary lookup - never ``getattr``, never a dynamic import.
    Anything not on the allowlist raises :class:`InvalidInputError`, which the
    error handlers already map to 422.
    """

    if not is_registered(name):
        permitted = ", ".join(sorted(REGISTERED_TOOLS))
        raise InvalidInputError(
            f"Tool {name!r} is not available. Permitted tools: {permitted}."
        )
    return TOOL_REGISTRY[name]
