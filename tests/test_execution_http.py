"""Exercise the real scheduler, HTTP transport, progress and output without a GPU."""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from benchmark_runner.execution import benchmark_generative_text
from benchmark_runner.auto_tune import _normalize
from benchmark_runner.output_dual_json import ITL_METRIC_KEY
from benchmark_runner.progress import ServerBenchmarkerProgress
from benchmark_runner.scenario_builder import build_scenario_args
from guidellm.benchmark.schemas import (
    GenerativeBenchmarkAccumulator,
    GenerativeBenchmarksReport,
)
from guidellm.schemas import GenerationRequest, RequestInfo
from guidellm.settings import settings


def _workload(tmp_path, with_images):
    if with_images:
        return [
            {
                "kind": "synthetic_image_text",
                "image_request_percent": 100,
                "images_per_request": 1,
                "width": 64,
                "height": 48,
                "format": "png",
                "prompt_tokens": 8,
                "output_tokens": 3,
            }
        ]
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"prompt": "hello world", "output_tokens": 3})
            for _ in range(100)
        )
    )
    return [str(dataset)]


@pytest.mark.parametrize(
    "with_errors,concurrency,with_images",
    [(True, 1, False), (False, 16, False), (False, 16, True)],
)
def test_real_http_streaming_goodput_errors_and_progress(
    tmp_path, monkeypatch, with_errors, concurrency, with_images
):
    monkeypatch.setattr(settings, "max_worker_processes", 1)
    updates = []

    class Handler(BaseHTTPRequestHandler):
        requests = 0
        requests_lock = threading.Lock()

        def log_message(self, *args):
            pass

        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError):
                # The completed-count boundary intentionally cancels streams.
                pass

        def do_GET(self):
            body = json.dumps({"data": [{"id": "test-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/progress":
                updates.append(payload)
                self.send_response(200)
                self.end_headers()
                return
            with Handler.requests_lock:
                Handler.requests += 1
                request_number = Handler.requests
            if with_errors and request_number % 5 == 0:
                body = (
                    b'{"error":{"message":"synthetic overload",'
                    b'"type":"CapacityError","code":429}}'
                )
                self.send_response(429)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for word in ["one", " two", " three"]:
                chunk = {"choices": [{"index": 0, "delta": {"content": word}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.005)
            self.wfile.write(
                b'data: {"choices":[],"usage":{"prompt_tokens":2,'
                b'"completion_tokens":3,"total_tokens":5}}\n\ndata: [DONE]\n\n'
            )
            self.wfile.flush()

        def do_PATCH(self):
            updates.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(200)
            self.end_headers()

    tokenizer = Tokenizer(
        WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer_path = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]"
    ).save_pretrained(tokenizer_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    target = f"http://127.0.0.1:{server.server_port}"
    scenario = build_scenario_args(
        {
            "backend": "openai_http_error_detail",
            "backend_kwargs": {"target": target, "model": "test-model"},
            "processor": str(tokenizer_path),
            "data": _workload(tmp_path, with_images),
            "profile": "concurrent",
            "rate": [concurrency],
            "min_completed_requests": 50,
            "max_seconds": 30,
            "sample_requests": 1,
            "metrics": {"slo": {"ttft_ms": 10000, "tpot_ms": 10000}, "warnings": []},
            "outputs": [str(tmp_path / "result.dual_json")],
        }
    )
    tracker = ServerBenchmarkerProgress(progress_url=target + "/progress")
    try:
        report, _ = asyncio.run(
            benchmark_generative_text(args=scenario, progress=tracker)
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert updates, "custom HTTP progress callback was lost"
    metrics = report.benchmarks[0].metrics
    assert metrics.request_totals.successful > 0
    if with_errors:
        assert metrics.request_totals.errored > 0
        assert 0 < metrics.slo_attainment < 1
    else:
        assert metrics.request_totals.errored == 0
        assert metrics.slo_attainment == 1
        assert _normalize(report.benchmarks[0], concurrency, 0).success >= 0.95
    assert metrics.request_goodput.successful.mean > 0
    summary = json.loads((tmp_path / "result.json").read_text())
    full = json.loads((tmp_path / "result.full.json").read_text())
    point = summary["benchmarks"][0]
    termination = point["termination"]
    assert termination == full["benchmarks"][0]["termination"]
    assert ("image_workload" in point) is with_images
    assert full["benchmarks"][0].get("image_workload") == point.get("image_workload")
    restored = GenerativeBenchmarksReport.model_validate(full)
    assert restored.benchmarks[0].metrics.request_totals == metrics.request_totals
    assert termination["reason"] == "min_requests"
    assert termination["requested"] == 50
    assert termination["processed"] >= 50
    assert _normalize(report.benchmarks[0], concurrency, 0).success == pytest.approx(
        metrics.request_totals.successful
        / (metrics.request_totals.total - termination["cancelled_at_boundary"])
    )
    if not with_errors:
        assert termination["cancelled_at_boundary"] == metrics.request_totals.incomplete
        # A queued request can be cancelled inside the time window without
        # entering GuideLLM's incomplete-request accumulator.
        benchmark = report.benchmarks[0]
        stop = benchmark.scheduler_state
        request = GenerationRequest()
        info = RequestInfo(
            request_id=request.request_id,
            status="cancelled",
            timings={"resolve_end": benchmark.scheduler_metrics.measure_end_time},
        )
        accumulator = GenerativeBenchmarkAccumulator(config=benchmark.config)
        accumulator.update_estimate(None, request, info, stop)
        assert not accumulator.incomplete.requests_stats
    assert (
        summary["benchmarks"][0]["metrics"]["slo_attainment"] == metrics.slo_attainment
    )
    if with_errors:
        assert "synthetic overload" in json.dumps(full)
        assert "CapacityError" in json.dumps(full)
    assert summary["benchmarks"][0]["metrics"][ITL_METRIC_KEY]["successful"]["max"] > 0
