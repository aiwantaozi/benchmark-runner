"""Per-modality metrics compiled from all measured requests before sampling."""

from __future__ import annotations

from typing import Any

from guidellm.benchmark.schemas.accumulator import GenerativeBenchmarkAccumulator
from guidellm.benchmark.schemas.report import GenerativeBenchmarksReport
from guidellm.schemas.base.statistics import DistributionSummary

from benchmark_runner.image_workload import redact_image_urls
from benchmark_runner.sampling import SamplingBenchmark


def _sanitize(value):
    if isinstance(value, str):
        return redact_image_urls(value)
    if isinstance(value, dict):
        return {key: _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    return value


class ImageBenchmarkAccumulator(GenerativeBenchmarkAccumulator):
    def update_estimate(self, response, request, info, scheduler_state):
        # The OpenAI handler serializes the full body into response.request_args.
        # Never accumulate those copies for vision requests. Error payloads can
        # echo invalid input too, so sanitize those before the report sees them.
        if request.input_metrics.image_count:
            info.error = redact_image_urls(info.error)
            info.traceback = redact_image_urls(info.traceback)
            if response is not None:
                response.request_args = None
                response.text = redact_image_urls(response.text)
                response.reasoning_text = redact_image_urls(response.reasoning_text)
                response.response_metrics = _sanitize(response.response_metrics)
                response.tool_calls = None
        super().update_estimate(response, request, info, scheduler_state)


def _distribution(key: str, values: list[float | None]) -> dict:
    samples = [value for value in values if value is not None]
    distribution = DistributionSummary.from_values(samples) if samples else None
    return {
        f"{key}_{statistic}": (
            (
                distribution.mean
                if statistic == "mean"
                else getattr(distribution.percentiles, statistic)
            )
            if distribution is not None
            else None
        )
        for statistic in ("mean", "p50", "p95", "p99")
    }


def _group(stats) -> dict[str, list]:
    groups: dict[str, list] = {"text": [], "image": []}
    for stat in stats:
        if stat.info.timings.request_start is not None:
            groups["image" if stat.input_metrics.image_count else "text"].append(stat)
    return groups


def _modalities(accumulator, start: float, end: float) -> dict:
    successful = _group(accumulator.completed.get_within_range(start, end))
    incomplete = _group(accumulator.incomplete.get_within_range(start, end))
    errored = _group(accumulator.errored.get_within_range(start, end))
    first_token = _group(
        accumulator.completed.get_within_range(
            start, end, end_func=lambda stat: stat.first_token_iteration
        )
    )
    result = {}
    for modality, done in successful.items():
        failed = errored[modality]
        unfinished = incomplete[modality]
        sent = done + failed + unfinished
        result[modality] = {
            "request_total": len(sent),
            "request_successful": len(done),
            "request_errored": len(failed),
            "request_incomplete": len(unfinished),
            "requests_per_second_mean": (
                len(done) / (end - start) if end > start else None
            ),
            **{
                field: sum(getattr(stat.input_metrics, field) or 0 for stat in sent)
                for field in ("image_count", "image_pixels", "image_bytes")
            },
            **_distribution(
                "time_to_first_token",
                [stat.time_to_first_token_ms for stat in first_token[modality]],
            ),
            **_distribution("request_latency", [stat.request_latency for stat in done]),
        }
    return result


class ImageBenchmark(SamplingBenchmark):
    request_modalities: dict[str, dict[str, Any]]
    image_workload: dict[str, Any]

    @classmethod
    def compile(cls, accumulator, scheduler_state) -> ImageBenchmark:
        result = super().compile(accumulator, scheduler_state)
        result.request_modalities = _modalities(
            accumulator, result.start_time, result.end_time
        )
        result.image_workload = {
            "generator_version": result.config.requests["image_generator"],
            "seed": result.config.requests["image_seed"],
        }
        return result


class ImageBenchmarksReport(GenerativeBenchmarksReport):
    benchmarks: list[ImageBenchmark]
