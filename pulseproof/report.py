"""Reproducible machine-readable and visual artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .signal import HIGH_HZ, LOW_HZ


def save_report(folder: str | Path, extraction, pulses, summary: dict, method: str, source_name: str) -> dict:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    report = {
        "project": "PulseProof",
        "version": "0.1.0",
        "analysis_type": "exploratory_rppg_not_deepfake_classification",
        "source_name": source_name,
        "settings": {"rppg_method": method, "pulse_band_hz": [LOW_HZ, HIGH_HZ]},
        "video": {
            "analyzed_duration_seconds": round(extraction.duration_s, 2),
            "sampled_fps": round(extraction.fps, 3),
            "frames_sampled": extraction.sampled_frames,
            "valid_face_frames": extraction.valid_frames,
            "face_coverage": round(extraction.coverage, 3),
            "longest_missing_face_run_seconds": round(extraction.longest_missing_run_seconds, 3),
            "median_normalized_face_motion": round(extraction.median_face_motion, 4),
            "relative_brightness_variation": round(extraction.brightness_variation, 4),
            "multiple_faces_observed": extraction.multiple_faces_observed,
            "face_detection": extraction.detection_mode,
        },
        "regions": {
            name: {
                "estimated_bpm": pulse.bpm,
                "peak_power_fraction": round(pulse.peak_power_fraction, 4),
                "valid_sample_fraction": round(pulse.valid_fraction, 3),
            }
            for name, pulse in pulses.items()
        },
        "reliability": summary,
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    names = list(extraction.regions)
    with (folder / "signals.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ["seconds"] + [f"{name}_{channel}" for name in names for channel in ("R", "G", "B")]
        columns += [f"{name}_rppg" for name in names]
        writer = csv.writer(handle)
        writer.writerow(columns)
        for i, t in enumerate(extraction.timestamps):
            writer.writerow([round(float(t), 6)] + [
                float(extraction.regions[name][i, c]) for name in names for c in range(3)
            ] + [float(pulses[name].filtered[i]) if name in pulses else "" for name in names])

    # Each plot is a separate, inspectable image.
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for name in names:
        ax.plot(extraction.timestamps, extraction.regions[name][:, 1], label=f"{name} green", alpha=0.8)
    ax.set(xlabel="Time (s)", ylabel="Median green channel (0–255)", title="Raw facial RGB trace (green channel)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "rgb_traces.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    for name, pulse in pulses.items():
        normalized = pulse.filtered / (np.std(pulse.filtered) + 1e-9)
        ax.plot(extraction.timestamps, normalized, label=name, alpha=0.8)
    ax.set(xlabel="Time (s)", ylabel="Bandpass-filtered rPPG (normalized)", title="Facial region pulse traces")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "pulse_traces.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    for name, pulse in pulses.items():
        band = (pulse.frequencies >= LOW_HZ) & (pulse.frequencies <= HIGH_HZ)
        power = pulse.power[band] / (pulse.power[band].max() + 1e-18)
        ax.plot(pulse.frequencies[band] * 60, power, label=name, alpha=0.8)
    ax.set(xlabel="Candidate pulse rate (bpm)", ylabel="Relative spectral power", title="Pulse-frequency spectra")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "pulse_spectrum.png", dpi=140)
    plt.close(fig)
    return report
