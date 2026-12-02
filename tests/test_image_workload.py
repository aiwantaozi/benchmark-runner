"""Exercise the vision workload through GuideLLM's real scheduler and HTTP."""

import asyncio
import base64
import hashlib
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

from PIL import Image
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from benchmark_runner.execution import benchmark_generative_text
from benchmark_runner.image_workload import IMAGE_GENERATOR, ImageTextDataArgs
from benchmark_runner.scenario_builder import build_scenario_args
from guidellm.settings import settings


@pytest.fixture
def local_tokenizer(tmp_path):
    vocab = {f"word{i}": i + 1 for i in range(32)}
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, **vocab}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    path = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]"
    ).save_pretrained(path)
    return path


def _data(format, percent=50):
    return {
        "kind": "synthetic_image_text",
        "image_request_percent": percent,
        "images_per_request": 2,
        "width": 64,
        "height": 48,
        "format": format,
        "prompt_tokens": 8,
        "output_tokens": 2,
    }


@pytest.mark.parametrize(
    "updates",
    [
        {"turns": 2},
        {"image_request_percent": 101},
        {"images_per_request": 9},
        {"width": 4096, "height": 4096, "images_per_request": 2},
    ],
)
def test_image_config_rejects_unsupported_request_shape(updates):
    with pytest.raises(ValueError):
        ImageTextDataArgs.model_validate({**_data("PNG"), **updates})


def test_encoded_image_limit_preserves_the_request_shape(monkeypatch):
    from guidellm.schemas import GenerationRequest

    from benchmark_runner import image_workload

    budget = 16 * 1024
    monkeypatch.setattr(image_workload, "MAX_REQUEST_IMAGE_BYTES", budget)
    args = ImageTextDataArgs.model_validate(
        {**_data("JPEG", 100), "width": 512, "height": 512}
    )

    request = GenerationRequest()
    image_workload._add_images(request, args, 37, 3, "measured")

    images = request.columns["image_column"]
    assert len(images) == 2
    for item in images:
        url = item["image"]
        assert url.startswith("data:image/jpeg;base64,")
        with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
            assert image.size == (512, 512)
            assert image.format == "JPEG"
            assert image.getcolors(maxcolors=1) is not None

    assert 0 < request.input_metrics.image_bytes <= budget


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_native_images_at_max_request_size(fmt):
    from guidellm.schemas import GenerationRequest

    from benchmark_runner import image_workload

    args = ImageTextDataArgs.model_validate(
        {
            **_data(fmt, 100),
            "images_per_request": 1,
            "width": 4096,
            "height": 4096,
        }
    )
    request = GenerationRequest()
    image_workload._add_images(request, args, 37, 3, "measured")

    (item,) = request.columns["image_column"]
    assert item["type"] == "image_base64"
    assert item["image_pixels"] == request.input_metrics.image_pixels == 4096**2
    assert 0 < item["image_bytes"] <= image_workload.MAX_REQUEST_IMAGE_BYTES
    assert item["image_bytes"] == request.input_metrics.image_bytes
    with Image.open(BytesIO(base64.b64decode(item["image"].split(",", 1)[1]))) as image:
        assert image.size == (4096, 4096)
        assert image.format == fmt


def test_local_image_generation_failure_precedes_backend_preflight(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from benchmark_runner import image_workload

    monkeypatch.setattr(image_workload, "MAX_REQUEST_IMAGE_BYTES", 2)
    args = ImageTextDataArgs.model_validate(_data("PNG", 100))
    backend = SimpleNamespace(process_startup=AsyncMock())

    with pytest.raises(ValueError, match="Encoded images exceed") as error:
        asyncio.run(image_workload.preflight_images(backend, args, 37))

    assert traceback.extract_tb(error.value.__traceback__)[-1].name == "_image"
    backend.process_startup.assert_not_awaited()


def test_stalled_streaming_preflight_rejects_partial_response(monkeypatch):
    import httpx

    from benchmark_runner import image_workload
    from benchmark_runner.openai_http_error_detail_backend import (
        OpenAIHTTPErrorDetailBackend,
        OpenAIHTTPErrorDetailBackendArgs,
    )

    class StalledStream(httpx.AsyncByteStream):
        stalled = False

        async def __aiter__(self):
            yield b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n'
            self.stalled = True
            await asyncio.Event().wait()

    stream = StalledStream()
    transport = httpx.MockTransport(
        lambda _: httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=stream
        )
    )
    backend = OpenAIHTTPErrorDetailBackend(
        OpenAIHTTPErrorDetailBackendArgs(target="http://test", model="vlm", stream=True)
    )

    async def start_backend():
        backend._async_client = httpx.AsyncClient(transport=transport)
        backend._in_process = True

    monkeypatch.setattr(backend, "process_startup", start_backend)
    monkeypatch.setattr(image_workload, "PREFLIGHT_TIMEOUT_SECONDS", 0.25)
    args = ImageTextDataArgs.model_validate(_data("PNG"))

    with pytest.raises(image_workload.ImagePreflightError, match="TimeoutError"):
        asyncio.run(image_workload.preflight_images(backend, args, 37))

    assert stream.stalled
    assert backend._async_client is None


@pytest.mark.parametrize(
    "fmt,stream,percent", [("PNG", True, 50), ("JPEG", False, 100)]
)
def test_send_real_image_requests_and_report_measured_modalities(  # noqa: C901
    tmp_path, local_tokenizer, monkeypatch, fmt, stream, percent
):
    monkeypatch.setattr(settings, "max_worker_processes", 1)
    captured = []

    class Target(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            captured.append(payload)
            body = {
                "choices": [{"index": 0, "message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 8,
                    "completion_tokens": 2,
                    "total_tokens": 10,
                },
            }
            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(
                    b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
                    b'data: {"choices":[],"usage":{"prompt_tokens":8,'
                    b'"completion_tokens":2,"total_tokens":10}}\n\ndata: [DONE]\n\n'
                )
            else:
                encoded = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Target)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    scenario = build_scenario_args(
        {
            "backend": "openai_http_error_detail",
            "backend_kwargs": {
                "target": f"http://127.0.0.1:{server.server_port}",
                "model": "qwen-vl-fixture",
                "stream": stream,
            },
            "processor": str(local_tokenizer),
            "data": [_data(fmt, percent)],
            "random_seed": 37,
            "profile": "concurrent",
            "rate": [1, 2],
            "max_requests": 12,
            "max_seconds": 25,
            "sample_requests": 1,
            "outputs": [str(tmp_path / "result.dual_json")],
        }
    )
    try:
        report, _ = asyncio.run(benchmark_generative_text(args=scenario))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert len(report.benchmarks) == 2
    assert len(captured) > 12
    assert captured[0]["max_completion_tokens"] == 1
    assert all(body["max_completion_tokens"] == 2 for body in captured[1:])
    hashes = []
    for payload in captured:
        messages = [m for m in payload["messages"] if m["role"] == "user"]
        (message,) = messages
        parts = message["content"]
        images = [p for p in parts if p["type"] == "image_url"]
        assert any(p["type"] == "text" for p in parts)
        assert len(images) in (0, 2)
        for part in images:
            content_type, data = part["image_url"]["url"].split(",", 1)
            assert content_type == f"data:image/{fmt.lower()};base64"
            encoded = base64.b64decode(data)
            with Image.open(BytesIO(encoded)) as image:
                assert image.size == (64, 48)
                assert image.format == fmt
            hashes.append(hashlib.sha256(encoded).hexdigest())
    assert len(hashes) == len(set(hashes))

    for path in (tmp_path / "result.json", tmp_path / "result.full.json"):
        raw = path.read_text()
        assert "data:image/" not in raw
        for result in json.loads(raw)["benchmarks"]:
            assert result["image_workload"] == {
                "generator_version": IMAGE_GENERATOR,
                "seed": 37,
            }
            modalities = result["request_modalities"]
            image = modalities["image"]
            assert image["request_total"] > 1, "metrics must precede request sampling"
            assert image["request_successful"] == image["request_total"]
            assert image["image_count"] == 2 * image["request_total"]
            assert image["image_pixels"] == image["image_count"] * 64 * 48
            assert image["image_bytes"] > 0
            assert image["request_latency_p95"] >= 0
            if stream:
                assert image["time_to_first_token_p95"] >= 0
            text = modalities["text"]
            if percent < 100:
                assert text["request_total"] > 1
            else:
                assert text["request_total"] == 0


def test_preflight_error_preserves_target_rejection_without_image_or_key(
    tmp_path, local_tokenizer, monkeypatch
):
    from benchmark_runner.image_workload import ImagePreflightError
    from benchmark_runner.progress import ServerBenchmarkerProgress

    monkeypatch.setattr(settings, "max_worker_processes", 1)
    calls = []
    progress_updates = []
    auth = "fixture-vision-key"

    class RejectingTarget(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            image = body["messages"][-1]["content"][1]["image_url"]["url"]
            error = json.dumps(
                {"error": {"message": f"Image input unsupported {auth} {image}"}}
            ).encode()
            self.send_response(422)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(error)))
            self.end_headers()
            self.wfile.write(error)

        def do_PATCH(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            progress_updates.append((self.headers.get("Authorization"), payload))
            self.send_response(200)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), RejectingTarget)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    scenario = build_scenario_args(
        {
            "backend": "openai_http_error_detail",
            "backend_kwargs": {
                "target": base,
                "model": "qwen-vl-fixture",
                "api_key": auth,
            },
            "processor": str(local_tokenizer),
            "data": [_data("PNG")],
            "max_requests": 2,
            "outputs": [str(tmp_path / "rejected.dual_json")],
        }
    )
    progress = ServerBenchmarkerProgress(base + "/progress", progress_auth="worker")
    try:
        with pytest.raises(ImagePreflightError, match="Image input unsupported"):
            asyncio.run(benchmark_generative_text(args=scenario, progress=progress))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert len(calls) == 1
    assert calls[0]["max_completion_tokens"] == 1
    assert not (tmp_path / "rejected.json").exists()
    ((authorization, payload),) = progress_updates
    assert authorization == "Bearer worker"
    assert payload["state"] == "error"
    message = payload["state_message"]
    assert "Image input unsupported" in message
    assert "data:image" not in message
    assert auth not in message


def test_probe_uses_distinct_images_and_same_seed_replays():
    from guidellm.schemas import GenerationRequest

    from benchmark_runner.image_workload import ImageWorkloadLoader

    class Loader:
        info = {}

        def __iter__(self):
            from types import SimpleNamespace

            yield SimpleNamespace(
                nodes={"single": SimpleNamespace(request=GenerationRequest())}
            )

    args = ImageTextDataArgs.model_validate(_data("JPEG", 100))

    def first_image(seed, stream):
        loader = ImageWorkloadLoader(Loader(), args, seed, stream)
        graph = next(iter(loader))
        return graph.nodes["single"].request.columns["image_column"][0]["image"]

    assert first_image(42, "measured") == first_image(42, "measured")
    assert first_image(42, "measured") != first_image(43, "measured")
    assert first_image(42, "measured") != first_image(42, "saturation_probe")
