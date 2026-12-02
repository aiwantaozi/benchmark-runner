"""GuideLLM 0.8.1 execution with runner-owned progress callbacks.

Adapted from GuideLLM v0.8.1's benchmark/entrypoints.py (Apache-2.0).
Its public entrypoint accepts only a boolean progress toggle. Use the same
component resolvers and Benchmarker lifecycle to retain our server tracker,
including on headless runs, without modifying upstream process-global state.
"""

from guidellm.benchmark import entrypoints as upstream
from guidellm.benchmark.progress import (
    CompositeBenchmarkerProgress,
    GenerativeConsoleBenchmarkerProgress,
    GenerativeLoggingBenchmarkerProgress,
)
from guidellm.schemas.benchmark import GenerativeMetricsArgs
from benchmark_runner.sampling import SamplingBenchmark

from benchmark_runner.image_report import (
    ImageBenchmark,
    ImageBenchmarkAccumulator,
    ImageBenchmarksReport,
)
from benchmark_runner.image_workload import (
    ImagePreflightError,
    ImageRun,
    ImageTextDataArgs,
    ImageWorkloadLoader,
    preflight_images,
)


async def benchmark_generative_text(
    args,
    progress=None,
    console=None,
    *,
    image_run: ImageRun | None = None,
    image_stream: str = "measured",
    **constraints,
):
    """Run a validated scenario and preserve custom trackers and conclusions."""
    spec = upstream.resolve_to_single_benchmark(args.get_benchmarks())
    metrics = spec.metrics
    if not isinstance(metrics, GenerativeMetricsArgs):
        raise TypeError("The runner requires generative metrics")

    trackers = [GenerativeLoggingBenchmarkerProgress()]
    if progress is True:
        trackers.append(GenerativeConsoleBenchmarkerProgress())
    elif progress is not None and progress is not False:
        trackers.append(progress)

    backend, model = await upstream.resolve_backend(
        backend_args=spec.backend, console=console
    )
    await upstream.resolve_tokenizer(args=spec, model=model, console=console)
    loader = await _request_loader(
        spec, backend, progress, console, image_run, image_stream
    )
    image_workload = isinstance(loader, ImageWorkloadLoader)
    profile = await upstream.resolve_profile(
        profile=spec.profile,
        constraints=upstream.resolve_constraints(spec, **constraints),
        console=console,
        random_seed=spec.seed.value,
    )
    outputs = await upstream.resolve_output_formats(spec.outputs, console=console)
    if image_workload:
        report = ImageBenchmarksReport(config=args, benchmarks=[])
        accumulator_class = ImageBenchmarkAccumulator
        benchmark_class = ImageBenchmark
    else:
        report = upstream.GenerativeBenchmarksReport(config=args)
        accumulator_class = upstream.GenerativeBenchmarkAccumulator
        benchmark_class = SamplingBenchmark
    benchmarker = upstream.Benchmarker()
    async for benchmark in benchmarker.run(
        accumulator_class=accumulator_class,
        benchmark_class=benchmark_class,
        requests=loader,
        backend=backend,
        profile=profile,
        environment=upstream.NonDistributedEnvironment(),
        progress=CompositeBenchmarkerProgress(trackers),
        sample_size=metrics.sample_size,
        warmup=spec.profile.warmup,
        cooldown=spec.profile.cooldown,
        prefer_response_metrics=metrics.prefer_response_metrics,
        slo=metrics.slo,
        confidence=metrics.confidence,
        warnings=metrics.warnings,
    ):
        if benchmark is not None:
            report.benchmarks.append(benchmark)
    if profile.conclusion is not None:
        report.conclusions.append(profile.conclusion)
    results = []
    for output_arg, output in zip(spec.outputs, outputs, strict=True):
        results.append((output_arg.kind, await output.finalize(report)))
    if console is not None:
        await upstream.GenerativeBenchmarkerConsole(console=console).finalize(report)
    return report, results


async def _request_loader(spec, backend, progress, console, image_run, image_stream):
    image_args = next(
        (item for item in spec.data if isinstance(item, ImageTextDataArgs)), None
    )
    if image_args is not None and (
        len(spec.data) != 1
        or getattr(spec.backend, "request_format", None) != "/v1/chat/completions"
    ):
        raise ValueError(
            "Synthetic images require one dataset and the Chat Completions endpoint"
        )

    loader = await upstream.create_data_loader(
        loader_config=spec.data_loader,
        data_config=spec.data if image_args is None else [image_args.text_args()],
        tokenizer_config=spec.tokenizer,
        column_mapper_config=spec.data_column_mapper,
        preprocessors_config=spec.data_preprocessors,
        finalizer_config=spec.data_finalizer,
        random_seed=spec.seed.value,
        console=console,
    )
    if image_args is None:
        return loader

    if image_run is None or not image_run.preflight_complete:
        try:
            await preflight_images(backend, image_args, spec.seed.value)
        except ImagePreflightError as error:
            notify = getattr(progress, "on_image_preflight_error", None)
            if notify:
                await notify(str(error))
            raise
        if image_run is not None:
            image_run.preflight_complete = True
    return ImageWorkloadLoader(loader, image_args, spec.seed.value, image_stream)
