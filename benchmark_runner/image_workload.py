"""Generate bounded, reproducible image inputs on GuideLLM's text workload."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from itertools import count
from random import Random
from typing import Any, Literal

from guidellm.schemas import GenerationRequest, RequestInfo, UsageMetrics
from guidellm.schemas.data import DataArgs, SyntheticTextDataArgs
from PIL import Image
from pydantic import Field, field_validator, model_validator

IMAGE_DATA_KIND = "synthetic_image_text"
IMAGE_GENERATOR = "tiled_rgb_v1"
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


def _digest(seed: int, stream: str, index: int, image: int = 0) -> int:
    key = f"{IMAGE_GENERATOR}:{seed}:{stream}:{index}:{image}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=16).digest(), "big")


def _encode_image(image: Image.Image, image_format: str) -> bytes:
    with BytesIO() as buffer:
        image.save(buffer, format=image_format.upper())
        return buffer.getvalue()


def _image(args: ImageTextDataArgs, seed: int, byte_budget: int) -> bytes:
    # Tiled RGB gives the model genuine pixels, without creating an arbitrarily
    # large PNG or making random-pixel generation client-side bound.
    pixels = Random(seed).randbytes(32 * 32 * 3)
    size = (args.width, args.height)
    with Image.frombytes("RGB", (32, 32), pixels) as tiles:
        with tiles.resize(size, Image.Resampling.BILINEAR) as image:
            data = _encode_image(image, args.format)
        if len(data) <= byte_budget:
            return data

        # Keep the image geometry and format. A flat field with one small
        # seeded tile compresses even at the maximum allowed dimensions.
        with Image.new("RGB", size, (pixels[0], pixels[1], pixels[2])) as image:
            image.paste(tiles, (0, 0))
            data = _encode_image(image, args.format)
        if len(data) > byte_budget:
            raise ValueError("Encoded images exceed 24 MiB per request")
        return data


def _add_images(
    request: GenerationRequest,
    args: ImageTextDataArgs,
    seed: int,
    index: int,
    stream: str,
) -> None:
    encoded = []
    size = 0
    byte_budget = MAX_REQUEST_IMAGE_BYTES // args.images_per_request
    for image_index in range(args.images_per_request):
        image = _image(args, _digest(seed, stream, index, image_index), byte_budget)
        size += len(image)
        data = base64.b64encode(image).decode("ascii")
        encoded.append({"image": f"data:image/{args.format};base64,{data}"})

    request.columns["image_column"] = encoded
    request.input_metrics.image_count = args.images_per_request
    request.input_metrics.image_pixels = (
        args.width * args.height * args.images_per_request
    )
    request.input_metrics.image_bytes = size


class ImageWorkloadLoader:
    """Assign image requests at the scheduler boundary without retaining input pixels."""

    def __init__(self, loader, args: ImageTextDataArgs, seed: int, stream: str):
        self.loader = loader
        self.args = args
        self.seed = seed
        self.stream = stream
        self._indices = count()
        self._phase = _digest(seed, "ratio", 0) % 100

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
    info = RequestInfo(request_id=request.request_id)

    async def resolve() -> None:
        await backend.process_startup()
        try:
            async for response, _ in backend.resolve(request, info):
                if response is not None:
                    return
            raise RuntimeError("The target returned no generation result")
        finally:
            await backend.process_shutdown()

    try:
        _add_images(request, args, seed, 0, "preflight")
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
