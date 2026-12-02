"""Evidence for intentional cancellations when a completed sample target stops a run."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

from guidellm.benchmark.schemas import GenerativeBenchmark
from pydantic import PrivateAttr


def within_window(stat: Any, start: float | None, end: float | None) -> bool:
    """Match GuideLLM's overlap rule for request metrics."""
    if start is None or end is None:
        return True
    stat_end = getattr(stat, "request_end_time", None)
    if stat_end is None or stat_end < start:
        return False
    stat_start = getattr(stat, "request_start_time", None)
    return (stat_end if stat_start is None else stat_start) <= end


@dataclass(frozen=True)
class SamplingBoundary:
    requested: int
    processed: int
    measured_count: int
    cancelled_ids: frozenset[str]

    def termination(self) -> dict:
        return {
            "reason": "min_requests",
            "requested": self.requested,
            "processed": self.processed,
            "cancelled_at_boundary": self.measured_count,
        }


def _time(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _cancelled_by_stop(stat: Any, stop: float) -> bool:
    info = stat.info
    timing = info.timings
    return (
        info.status == "cancelled"
        and info.error == "Request was cancelled"
        and not info.traceback
        and timing.request_end is None
        # GuideLLM leaves never-started cancellations out of the request metrics.
        and _time(timing.resolve_start)
        and timing.resolve_start <= stop
        and _time(timing.resolve_end)
        and timing.resolve_end >= stop
    )


def collect_sampling_boundary(
    benchmark: GenerativeBenchmark, incomplete: Iterable
) -> SamplingBoundary | None:
    state = benchmark.scheduler_state
    actions = state.end_processing_constraints or {}
    if actions.keys() != {"min_requests"}:
        return None
    action = actions["min_requests"]
    if action.request_processing not in ("stop_local", "stop_all"):
        return None
    metadata = action.metadata or {}
    requested = metadata.get("min_requests")
    processed = metadata.get("processed_requests")
    stop = state.end_processing_time
    window = benchmark.scheduler_metrics
    start, end = window.measure_start_time, window.measure_end_time
    if (
        metadata.get("processed_exceeded") is not True
        or type(requested) is not int
        or type(processed) is not int
        or not 0 < requested <= processed
        or not all(_time(timing) for timing in (stop, start, end))
        or end < start
    ):
        return None

    cancelled_ids: set[str] = set()
    measured_ids: set[str] = set()
    for stat in incomplete:
        if not stat.request_id or not _cancelled_by_stop(stat, stop):
            continue
        cancelled_ids.add(stat.request_id)
        if within_window(stat, start, end):
            measured_ids.add(stat.request_id)
    totals = benchmark.metrics.request_totals
    measured_count = len(measured_ids)
    if measured_count > min(
        totals.incomplete, totals.total - totals.successful - totals.errored
    ):
        return None
    return SamplingBoundary(
        requested, processed, measured_count, frozenset(cancelled_ids)
    )


class SamplingBenchmark(GenerativeBenchmark):
    """Keep the evidence derived from the complete accumulator before sampling."""

    _sampling_boundary: SamplingBoundary | None = PrivateAttr(default=None)

    @classmethod
    def compile(cls, accumulator, scheduler_state):
        compiled = super().compile(accumulator, scheduler_state)
        # GuideLLM constructs the base model. Reuse its validated values without
        # reserializing or copying the potentially large request list.
        result = cls.model_construct(
            **{
                name: getattr(compiled, name)
                for name in GenerativeBenchmark.model_fields
            }
        )
        result._sampling_boundary = collect_sampling_boundary(
            result, accumulator.incomplete.requests_stats
        )
        return result


def sampling_boundary(benchmark: Any) -> SamplingBoundary | None:
    return getattr(benchmark, "_sampling_boundary", None)
