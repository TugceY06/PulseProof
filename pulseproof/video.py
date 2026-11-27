"""Video decoding, face detection, and multi-region RGB sampling."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Regions within a detected face (fractional x0, y0, x1, y1).
# Rectangles are provisional: landmark-based skin masks are a future upgrade.
REGIONS = {
    "left_cheek": (0.13, 0.53, 0.39, 0.77),
    "right_cheek": (0.61, 0.53, 0.87, 0.77),
    "forehead": (0.32, 0.13, 0.68, 0.28),
}


@dataclass
class RGBExtraction:
    timestamps: np.ndarray
    regions: dict[str, np.ndarray]
    fps: float
    sampled_frames: int
    valid_frames: int
    duration_s: float
    median_face_motion: float
    brightness_variation: float
    longest_missing_run_seconds: float
    multiple_faces_observed: bool
    detection_mode: str

    @property
    def coverage(self) -> float:
        return self.valid_frames / self.sampled_frames if self.sampled_frames else 0.0


def _clip_face(box: tuple[int, int, int, int], width: int, height: int):
    x, y, w, h = (int(n) for n in box)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 + 12 or y1 <= y0 + 12:
        return None
    return np.array([x0, y0, x1 - x0, y1 - y0], dtype=np.float64)


def _region_rgb(bgr_frame: np.ndarray, box: np.ndarray, region: tuple[float, ...]) -> np.ndarray:
    x, y, w, h = box
    left, top, right, bottom = region
    height, width = bgr_frame.shape[:2]
    x0 = max(0, min(width, int(x + w * left)))
    x1 = max(0, min(width, int(x + w * right)))
    y0 = max(0, min(height, int(y + h * top)))
    y1 = max(0, min(height, int(y + h * bottom)))
    patch = bgr_frame[y0:y1, x0:x1]
    if patch.size == 0 or patch.shape[0] * patch.shape[1] < 30:
        return np.array([np.nan, np.nan, np.nan])
    # Avoid hard-coded skin-tone thresholds that exclude darker skin.
    return np.median(patch.reshape(-1, 3).astype(np.float64), axis=0)[::-1]  # BGR -> RGB


def extract_rgb(
    path: str | Path,
    *,
    sample_fps: float = 15.0,
    max_seconds: float = 45.0,
    face_box: tuple[int, int, int, int] | None = None,
) -> RGBExtraction:
    """Sample RGB from three face regions. Does not establish video authenticity."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    if sample_fps < 5 or max_seconds < 1:
        raise ValueError("sample_fps must be >=5 and max_seconds >=1")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not decode video. Try converting it to MP4 with FFmpeg.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps < 5 or fps > 240:
            raise ValueError("Video frame rate is missing or unsupported (expected 5–240 fps).")
        stride = max(1, round(fps / sample_fps))
        actual_fps = fps / stride
        detector = None
        if face_box is None:
            xml = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            detector = cv2.CascadeClassifier(xml)
            if detector.empty():
                raise RuntimeError("OpenCV face detector could not be initialized")
        times: list[float] = []
        traces: dict[str, list[np.ndarray]] = {k: [] for k in REGIONS}
        movements: list[float] = []
        brightness: list[float] = []
        prev_face = None
        previous_center = None
        stale_count = 0
        multi_faces = False
        frame_index = -1
        last_elapsed = 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            elapsed = frame_index / fps
            if elapsed > max_seconds:
                break
            if frame_index % stride != 0:
                continue
            last_elapsed = elapsed
            height, width = frame.shape[:2]
            face = None
            if face_box is not None:
                face = _clip_face(face_box, width, height)
            else:
                # Re-detect twice a second; re-use recent detections between checks.
                detect_every = max(1, round(actual_fps / 2))
                if (len(times) % detect_every == 0) or prev_face is None:
                    # Face detection at reduced resolution keeps 4K/HD clips practical.
                    scale = min(1.0, 720.0 / width)
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if scale < 1.0:
                        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                                          interpolation=cv2.INTER_AREA)
                    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                                      minSize=(65, 65))
                    if len(faces) > 1:
                        multi_faces = True
                    if len(faces):
                        candidate = max(faces, key=lambda item: item[2] * item[3])
                        candidate = tuple(round(float(v) / scale) for v in candidate)
                        candidate = _clip_face(candidate, width, height)
                        if candidate is not None:
                            if prev_face is not None:
                                # Smooth box jitter, but avoid smoothing across hard jumps.
                                separation = np.linalg.norm(candidate[:2] - prev_face[:2])
                                if separation < 0.25 * max(candidate[2], candidate[3]):
                                    candidate = 0.7 * prev_face + 0.3 * candidate
                            prev_face = candidate
                            stale_count = 0
                        else:
                            stale_count += 1
                    else:
                        stale_count += 1
                if prev_face is not None and stale_count <= 1:
                    face = prev_face
                # Do not keep using an old box after a detection failure.
                if stale_count > 1:
                    prev_face = None
            if face is not None:
                center = face[:2] + face[2:] / 2
                if previous_center is not None and face_box is None:
                    displacement = float(np.linalg.norm(center - previous_center) / max(face[2], face[3]))
                    movements.append(displacement)
                previous_center = center
                vals = {k: _region_rgb(frame, face, roi) for k, roi in REGIONS.items()}
                brightness.append(float(np.mean([v.mean() for v in vals.values()])))
            else:
                previous_center = None
                vals = {k: np.full(3, np.nan) for k in REGIONS}
            times.append(elapsed)
            for k, v in vals.items():
                traces[k].append(v)
        if len(times) == 0:
            raise ValueError("No frames could be sampled from the video")
        arr = {k: np.asarray(v, dtype=np.float64) for k, v in traces.items()}
        valid_mask = np.isfinite(arr["left_cheek"]).all(axis=1)
        valid = int(valid_mask.sum())
        missing_run = longest_missing_run = 0
        for is_valid in valid_mask:
            missing_run = 0 if is_valid else missing_run + 1
            longest_missing_run = max(longest_missing_run, missing_run)
        variation = float(np.std(brightness) / (np.mean(brightness) + 1e-8)) if brightness else 0.0
        return RGBExtraction(
            timestamps=np.asarray(times), regions=arr, fps=actual_fps,
            sampled_frames=len(times), valid_frames=valid, duration_s=last_elapsed,
            median_face_motion=float(np.median(movements)) if movements else 0.0,
            brightness_variation=variation,
            longest_missing_run_seconds=float(longest_missing_run / actual_fps),
            multiple_faces_observed=multi_faces,
            detection_mode="manual-box" if face_box is not None else "haar-face-detector",
        )
    finally:
        cap.release()
