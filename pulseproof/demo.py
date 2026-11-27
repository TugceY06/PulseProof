"""Generate an explicitly synthetic signal-processing test clip, not a real face/deepfake."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


DEMO_BOX = (80, 45, 160, 170)


def make_demo(path: str | Path, seconds: float = 20, fps: int = 30,
              pulse_bpm: float = 75) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    if not writer.isOpened():
        raise RuntimeError("Cannot create MP4 demo with installed OpenCV")
    try:
        for n in range(round(seconds * fps)):
            t = n / fps
            wave = np.sin(2 * np.pi * (pulse_bpm / 60) * t)
            frame = np.full((240, 320, 3), 46, dtype=np.uint8)
            # BGR patch values vary by distinct amounts, mimicking subtle RGB changes.
            bgr = np.clip(np.array([88, 115, 155]) + wave * np.array([0.5, 3.5, 1.0]), 0, 255)
            frame[45:215, 80:240] = bgr.astype(np.uint8)
            cv2.putText(frame, "SYNTHETIC SIGNAL TEST ONLY", (27, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1)
            writer.write(frame)
    finally:
        writer.release()
    return path
