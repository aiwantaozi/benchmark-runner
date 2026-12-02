"""Generate bounded, reproducible image inputs on GuideLLM's text workload."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import count
from typing import Any, Literal

from guidellm.schemas import GenerationRequest, RequestInfo, UsageMetrics
from guidellm.schemas.data import DataArgs, SyntheticTextDataArgs
from guidellm.utils.vision import synthesize_image
from pydantic import Field, field_validator, model_validator

IMAGE_DATA_KIND = "synthetic_image_text"
IMAGE_GENERATOR = "guidellm_0.8.1_checkerboard_v1"
MAX_IMAGE_COUNT = 8
MAX_IMAGE_DIMENSION = 4096
MAX_REQUEST_PIXELS = 4096 * 4096
MAX_REQUEST_IMAGE_BYTES = 24 * 1024 * 1024
PREFLIGHT_TIMEOUT_SECONDS = 60


class ImagePreflightError(RuntimeError):
    """The target refused a standalone vision request."""


_IMAGE_URL = re.compile(r"data:image/[^\s,;\"']+;base64,[A-Za-z0-9+/=\-_]*")


@DataArgs.register(IMAGE_DATA_KIND)
class ImageTextDataArgs(SyntheticTextDataArgs):
    kind: Literal["synthetic_image_text"] = IMAGE_DATA_KIND  # type: ignore[assignment]
    image_request_percent: int = Field(ge=1, le=100, strict=True)
    images_per_request: int = Field(ge=1, le=MAX_IMAGE_COUNT, strict=True)
    width: int = Field(ge=1, le=MAX_IMAGE_DIMENSION, strict=True)
    height: int = Field(ge=1, le=MAX_IMAGE_DIMENSION, strict=True)
    format: Literal["jpeg", "png"]

    @field_validator("format", mode="before")
    @classmethod
    def normalize_format(cls, value: Any) -> Any:
        return value.lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def check_request_size_and_turns(self) -> ImageTextDataArgs:
        if self.width * self.height * self.images_per_request > MAX_REQUEST_PIXELS:
            raise ValueError(
                f"Image requests must not exceed {MAX_REQUEST_PIXELS} pixels"
            )
        if (
            self.turns != 1
            or self.tool_call_turns
            or self.server_tool_call_turns
            or self.branches
        ):
            raise ValueError(
                "Synthetic image workloads require one user turn per request"
            )
        return self

    def text_args(self) -> SyntheticTextDataArgs:
        fields = set(SyntheticTextDataArgs.model_fields) - {"kind"}
        return SyntheticTextDataArgs.model_validate(self.model_dump(include=fields))


def _stream_seed(seed: int, stream: str) -> int:
    # Preserve the original seed-to-phase mapping for image/text selection.
    key = f"tiled_rgb_v1:{seed}:{stream}:0:0".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=16).digest(), "big")


def _image(
    args: ImageTextDataArgs, seed: int, row_index: int, byte_budget: int
) -> dict[str, Any]:
    # Use a more compressible native pattern if needed, with the same image geometry.
    for content in ("checkerboard", "solid"):
        image = synthesize_image(
            args.width,
            args.height,
            content=content,
            image_format=args.format,
            seed=seed,
            row_index=row_index,
        )
        if image["image_bytes"] <= byte_budget:
            return image
    raise ValueError("Encoded images exceed 24 MiB per request")


def _add_images(
    request: GenerationRequest,
    args: ImageTextDataArgs,
    seed: int,
    index: int,
    stream: str,
) -> None:
    stream_seed = _stream_seed(seed, stream)
    first_row = index * args.images_per_request
    byte_budget = MAX_REQUEST_IMAGE_BYTES // args.images_per_request
    encoded = [
        _image(args, stream_seed, first_row + offset, byte_budget)
        for offset in range(args.images_per_request)
    ]

    request.columns["image_column"] = encoded
    request.input_metrics.image_count = len(encoded)
    request.input_metrics.image_pixels = sum(image["image_pixels"] for image in encoded)
    request.input_metrics.image_bytes = sum(image["image_bytes"] for image in encoded)


class ImageWorkloadLoader:
    """Assign image requests at the scheduler boundary without retaining input pixels."""

    def __init__(self, loader, args: ImageTextDataArgs, seed: int, stream: str):
        self.loader = loader
        self.args = args
        self.seed = seed
        self.stream = stream
        self._indices = count()
        self._phase = _stream_seed(seed, "ratio") % 100

    @property
    def info(self) -> dict[str, Any]:
        return {
            **self.loader.info,
            "image_generator": IMAGE_GENERATOR,
            "image_seed": self.seed,
        }

    def __iter__(self) -> Iterator:
        ratio = self.args.image_request_percent
        for graph in self.loader:
            (node,) = graph.nodes.values()
            index = next(self._indices)
            before = self._phase + index * ratio
            if (before + ratio) // 100 > before // 100:
                _add_images(node.request, self.args, self.seed, index, self.stream)
            yield graph


@dataclass
class ImageRun:
    """Keep the target preflight separate from all points in a single run."""

    preflight_complete: bool = False

    def options(self, scenario, stream: str = "measured") -> dict[str, Any]:
        spec = getattr(scenario, "spec", None)
        if any(
            isinstance(data, ImageTextDataArgs) for data in getattr(spec, "data", ())
        ):
            return {"image_run": self, "image_stream": stream}
        return {}


def redact_image_urls(value: str | None) -> str | None:
    return _IMAGE_URL.sub("[image omitted]", value) if value else value


async def preflight_images(backend, args: ImageTextDataArgs, seed: int) -> None:
    """Send one short image-bearing request outside all benchmark windows."""
    request = GenerationRequest(
        columns={"text_column": ["Describe the image."]},
        output_metrics=UsageMetrics(text_tokens=1),
    )
    _add_images(request, args, seed, 0, "preflight")
    info = RequestInfo(request_id=request.request_id)

    async def resolve() -> None:
        await backend.process_startup()
        try:
            received_response = False
            async for response, _ in backend.resolve(request, info):
                # A cancelled stream can yield a partial response before raising.
                if response is not None:
                    received_response = True
            if not received_response:
                raise RuntimeError("The target returned no generation result")
        finally:
            await backend.process_shutdown()

    try:
        await asyncio.wait_for(resolve(), timeout=PREFLIGHT_TIMEOUT_SECONDS)
    except Exception as exc:
        detail = redact_image_urls(str(exc)) or type(exc).__name__
        api_key = getattr(getattr(backend, "_args", None), "api_key", None)
        if api_key:
            reveal = getattr(api_key, "get_secret_value", None)
            key = reveal() if reveal else str(api_key)
            if key:
                detail = detail.replace(key, "[secret omitted]")
        raise ImagePreflightError(
            f"Image workload preflight failed: {detail}"
        ) from None
