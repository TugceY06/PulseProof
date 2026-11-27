"""Main PulseProof video pipeline."""
from __future__ import annotations

from pathlib import Path

from .report import save_report
from .signal import process_region, summarize_reliability
from .video import extract_rgb


def analyze_video(
    video: str | Path, out: str | Path, *, method: str = "pos",
    max_seconds: float = 45, sample_fps: float = 15,
    face_box: tuple[int, int, int, int] | None = None,
) -> dict:
    extraction = extract_rgb(video, sample_fps=sample_fps, max_seconds=max_seconds, face_box=face_box)
    pulses = {}
    errors = {}
    for name, rgb in extraction.regions.items():
        try:
            pulses[name] = process_region(rgb, extraction.fps, method=method)
        except ValueError as exc:
            errors[name] = str(exc)
    summary = summarize_reliability(
        pulses, coverage=extraction.coverage, duration_s=extraction.duration_s,
        median_motion=extraction.median_face_motion,
        brightness_variation=extraction.brightness_variation,
        multiple_faces=extraction.multiple_faces_observed,
        longest_missing_run_seconds=extraction.longest_missing_run_seconds,
    )
    if errors:
        summary["warnings"].append("Insufficient data for: " + ", ".join(sorted(errors)))
    summary["region_processing_errors"] = errors
    return save_report(out, extraction, pulses, summary, method, Path(video).name)
