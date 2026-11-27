"""Signal processing and provisional, noncalibrated reliability heuristics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

LOW_HZ = 0.70   # 42 bpm
HIGH_HZ = 3.00  # 180 bpm


@dataclass
class RegionPulse:
    raw: np.ndarray
    filtered: np.ndarray
    frequencies: np.ndarray
    power: np.ndarray
    bpm: float | None
    peak_power_fraction: float
    valid_fraction: float


def fill_missing(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    rgb = np.asarray(rgb, dtype=np.float64)
    valid = np.all(np.isfinite(rgb), axis=1)
    fraction = float(valid.mean()) if len(valid) else 0.0
    if valid.sum() < 2:
        raise ValueError("Not enough valid RGB samples")
    positions = np.arange(len(rgb))
    fixed = np.column_stack([
        np.interp(positions, positions[valid], rgb[valid, c])
        for c in range(3)
    ])
    return fixed, fraction


def extract_pos(rgb: np.ndarray, fps: float) -> np.ndarray:
    """Independent implementation of overlapping-window POS (Wang et al., 2017)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    window = max(8, round(1.6 * fps))
    if len(rgb) < window:
        raise ValueError("Insufficient samples for POS")
    hop = max(1, round(window / 4))
    output = np.zeros(len(rgb), dtype=np.float64)
    weights = np.zeros(len(rgb), dtype=np.float64)
    ends = list(range(window, len(rgb) + 1, hop))
    if not ends or ends[-1] != len(rgb):
        ends.append(len(rgb))
    taper = np.hanning(window) + 1e-3
    for end in ends:
        segment = rgb[end - window:end]
        norm = segment / np.maximum(segment.mean(axis=0), 1e-8) - 1
        x = norm[:, 1] - norm[:, 2]
        y = -2 * norm[:, 0] + norm[:, 1] + norm[:, 2]
        alpha = np.std(x) / (np.std(y) + 1e-8)
        pulse = x + alpha * y
        pulse = pulse - pulse.mean()
        output[end - window:end] += pulse * taper
        weights[end - window:end] += taper
    return output / np.maximum(weights, 1e-8)


def extract_chrom(rgb: np.ndarray, fps: float) -> np.ndarray:
    """Windowed CHROM implementation following de Haan & Jeanne (2013)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    window = max(8, round(1.6 * fps))
    if len(rgb) < window:
        raise ValueError("Insufficient samples for CHROM")
    hop = max(1, round(window / 4))
    output = np.zeros(len(rgb), dtype=np.float64)
    weights = np.zeros(len(rgb), dtype=np.float64)
    ends = list(range(window, len(rgb) + 1, hop))
    if ends[-1] != len(rgb):
        ends.append(len(rgb))
    taper = np.hanning(window) + 1e-3
    for end in ends:
        segment = rgb[end - window:end]
        norm = segment / np.maximum(segment.mean(axis=0), 1e-8) - 1
        x = 3 * norm[:, 0] - 2 * norm[:, 1]
        y = 1.5 * norm[:, 0] + norm[:, 1] - 1.5 * norm[:, 2]
        alpha = np.std(x) / (np.std(y) + 1e-8)
        pulse = x - alpha * y
        output[end - window:end] += (pulse - pulse.mean()) * taper
        weights[end - window:end] += taper
    return output / np.maximum(weights, 1e-8)


def process_region(rgb: np.ndarray, fps: float, method: str = "pos") -> RegionPulse:
    clean, valid_fraction = fill_missing(rgb)
    if fps <= 2 * HIGH_HZ:
        raise ValueError("Frame rate too low to analyze heartbeat frequencies")
    fn = {"pos": extract_pos, "chrom": extract_chrom, "green":
          lambda values, rate: values[:, 1] / np.mean(values[:, 1]) - 1}.get(method)
    if fn is None:
        raise ValueError(f"Unknown method: {method}")
    raw = fn(clean, fps)
    raw = signal.detrend(raw)
    sos = signal.butter(3, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=fps, output="sos")
    filtered = signal.sosfiltfilt(sos, raw)
    freqs, power = signal.welch(filtered, fs=fps, nperseg=min(len(filtered), round(fps * 16)),
                                nfft=max(2048, round(fps * 16)))
    band = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
    if not band.any() or np.max(power[band]) <= 1e-18:
        return RegionPulse(raw, filtered, freqs, power, None, 0.0, valid_fraction)
    peak_f = float(freqs[band][np.argmax(power[band])])
    peak_range = band & (np.abs(freqs - peak_f) <= 0.12)
    peak_fraction = float(power[peak_range].sum() / max(power[band].sum(), 1e-18))
    return RegionPulse(raw, filtered, freqs, power, round(peak_f * 60, 1),
                       peak_fraction, valid_fraction)


def summarize_reliability(
    pulses: dict[str, RegionPulse], *, coverage: float, duration_s: float,
    median_motion: float, brightness_variation: float, multiple_faces: bool,
    longest_missing_run_seconds: float = 0,
) -> dict:
    """Exploratory gate; scores and thresholds have NOT been clinically/calibration validated."""
    usable = {k: p for k, p in pulses.items() if p.bpm is not None and p.valid_fraction >= 0.70}
    peaks = [p.peak_power_fraction for p in usable.values()]
    rates = [p.bpm for p in usable.values()]
    agree_pairs = [abs(rates[i] - rates[j]) <= 12 for i in range(len(rates))
                   for j in range(i + 1, len(rates))]
    agreement = float(np.mean(agree_pairs)) if agree_pairs else 0.0
    spectral = float(np.median(peaks)) if peaks else 0.0
    spectral_score = float(np.clip((spectral - 0.15) / 0.45, 0, 1))
    motion_score = float(np.clip(1 - median_motion / 0.045, 0, 1))
    # A simple transparent heuristic, not probability or calibrated confidence.
    quality = float(0.40 * spectral_score + 0.30 * agreement + 0.20 * coverage + 0.10 * motion_score)
    warnings = []
    if duration_s < 12:
        warnings.append("Short video: at least 12 seconds recommended")
    if coverage < 0.80:
        warnings.append("Face tracking was unreliable (under 80% usable frames)")
    if longest_missing_run_seconds > 0.5:
        warnings.append("Face was missing for over half a second; interpolation may be misleading")
    if len(usable) < 2:
        warnings.append("Fewer than two facial regions produced usable signals")
    if agreement < 0.50:
        warnings.append("Pulse estimates disagree across facial regions")
    if spectral < 0.20:
        warnings.append("No sufficiently concentrated pulse-frequency peak")
    if median_motion > 0.045:
        warnings.append("Substantial apparent face movement")
    if brightness_variation > 0.08:
        warnings.append("Large brightness changes may distort rPPG")
    if multiple_faces:
        warnings.append("Multiple faces detected; analysis tracks the largest detected face")
    passes = (duration_s >= 12 and coverage >= 0.80
              and longest_missing_run_seconds <= 0.5 and len(usable) >= 2
              and agreement >= 0.50 and spectral >= 0.20 and quality >= 0.60
              and not multiple_faces)
    conclusion = "measurable_pulse_pattern" if passes else "inconclusive"
    if not passes and not warnings:
        warnings.append("Signal quality did not pass the experimental reliability threshold")
    return {
        "status": conclusion,
        "experimental_quality_index": round(quality, 3),
        "regional_peak_agreement": round(agreement, 3),
        "median_peak_power_fraction": round(spectral, 3),
        "usable_regions": len(usable),
        "estimated_bpm_median": round(float(np.median(rates)), 1) if rates else None,
        "warnings": warnings,
        "important_limitation": (
            "This result is NOT a real/fake verdict. rPPG is affected by compression, "
            "movement, lighting and synthetic manipulation. Scores are uncalibrated heuristics."
        ),
    }
