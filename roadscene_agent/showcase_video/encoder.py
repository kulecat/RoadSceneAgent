"""Streaming H.264 encoder for showcase frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import imageio.v2 as imageio
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class EncodeResult:
    video_path: Path
    poster_path: Path
    frame_count: int
    fps: int


def encode_video(
    frames: Iterable[Image.Image],
    output_path: str | Path,
    *,
    fps: int,
    poster_path: str | Path,
    poster_index: int,
) -> EncodeResult:
    video_target = Path(output_path)
    poster_target = Path(poster_path)
    video_target.parent.mkdir(parents=True, exist_ok=True)
    poster_target.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        video_target,
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        ffmpeg_log_level="error",
        macro_block_size=None,
    )
    poster_frame: Image.Image | None = None
    last_frame: Image.Image | None = None
    frame_count = 0
    try:
        for frame_count, frame in enumerate(frames, start=1):
            rgb = frame.convert("RGB")
            writer.append_data(np.asarray(rgb))
            last_frame = rgb.copy()
            if frame_count - 1 == poster_index:
                poster_frame = rgb.copy()
    finally:
        writer.close()
    if frame_count == 0 or last_frame is None:
        raise ValueError("cannot encode an empty frame sequence")
    (poster_frame or last_frame).save(poster_target, dpi=(300, 300), optimize=True)
    return EncodeResult(
        video_path=video_target,
        poster_path=poster_target,
        frame_count=frame_count,
        fps=fps,
    )
