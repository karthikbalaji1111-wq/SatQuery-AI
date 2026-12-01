"""Measurements already made, kept for the next identical request.

A satellite scene in the archive never changes, and every analysis here is
deterministic: the same scenes, read with the same code and the same request,
give the same numbers to the last digit. Re-reading hundreds of megabytes of
radar from another continent to get them again is the slowest thing this
service does - a flood map takes minutes - and a demonstration asks the same
question many times.

So a completed result is kept, keyed by the WHOLE analysis request: the
selected scene ids, every scene the catalog returned, the windows, the
geometry and every flag. Anything that differs - a new scene in the catalog, a
different area, another index - is a different key and is measured afresh.
Nothing is shared across processes and nothing survives a restart or a
deploy, so a change to the code can never be answered with an old result.

Only a result in which every requested analysis completed is kept. A read that
failed (an upstream timeout, a provider throttling the signing service) is
transient, and keeping it would repeat a failure the next request might not
have.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from collections.abc import Callable

from app.services.analysis.schemas import AnalysisRequest, AnalysisResult


class AnalysisCache:
    """A small, bounded, expiring store of completed analysis results."""

    def __init__(
        self,
        *,
        max_entries: int = 16,
        ttl_seconds: float = 6 * 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max = max_entries
        self._ttl = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, AnalysisResult]] = OrderedDict()

    @staticmethod
    def key(request: AnalysisRequest) -> str:
        """The request, every field of it, as one digest."""

        return hashlib.sha256(request.model_dump_json().encode()).hexdigest()

    def get(self, key: str) -> AnalysisResult | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, result = entry
        if self._clock() - stored_at > self._ttl:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        # A copy: a caller that edits its result must not edit the stored one.
        return result.model_copy(deep=True)

    def put(self, key: str, result: AnalysisResult) -> bool:
        """Keep ``result`` if it is complete; say whether it was kept."""

        if self._max <= 0 or not keepable(result):
            return False
        self._entries[key] = (self._clock(), result.model_copy(deep=True))
        self._entries.move_to_end(key)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)
        return True

    def __len__(self) -> int:
        return len(self._entries)


def keepable(result: AnalysisResult) -> bool:
    """Every requested analysis completed - nothing transient is kept."""

    outcomes = result.analysis_outcomes
    return bool(outcomes) and all(o.status == "completed" for o in outcomes)
