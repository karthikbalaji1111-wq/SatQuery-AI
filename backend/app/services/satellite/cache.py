"""Catalog answers and scene previews already fetched, kept for the next run.

Before any measurement starts, a run searches the catalog for every time
window and downloads a preview of each chosen scene. Both are slow and both
are repeated exactly whenever the same question is asked again. Neither
changes once the archive for those dates has settled:

* a catalog search for a period that ended weeks ago returns the same scenes
  every time - the satellite cannot go back and take more pictures;
* a preview is a fixed rendering of one archived scene over one area.

So both are kept here, bounded (least recently used goes first) and expiring.
Each is keyed by everything that decides its content, so any difference - a
new area, another period, another asset - is a separate entry fetched afresh.
Nothing is shared across processes or survives a restart, and a failure is
never kept.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel


class ModelCache[M: BaseModel]:
    """A small, bounded, expiring store of validated response models."""

    def __init__(
        self,
        *,
        max_entries: int,
        ttl_seconds: float = 6 * 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max = max_entries
        self._ttl = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, M]] = OrderedDict()

    @staticmethod
    def key(*parts: Any) -> str:
        """Every part, in order, as one digest."""

        text = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()

    def get(self, key: str) -> M | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, value = entry
        if self._clock() - stored_at > self._ttl:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        # A copy: a caller that edits what it was given must not edit the store.
        return value.model_copy(deep=True)

    def put(self, key: str, value: M) -> None:
        if self._max <= 0:
            return
        self._entries[key] = (self._clock(), value.model_copy(deep=True))
        self._entries.move_to_end(key)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)
