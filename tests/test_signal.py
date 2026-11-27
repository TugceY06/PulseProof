import numpy as np
import pytest

from pulseproof.signal import extract_chrom, extract_pos, process_region, summarize_reliability


def test_pos_recovers_synthetic_frequency():
    fps = 30
    t = np.arange(30 * fps) / fps
    rgb = np.column_stack([
        155 + 1.0 * np.sin(2 * np.pi * 1.25 * t),
        115 + 3.5 * np.sin(2 * np.pi * 1.25 * t),
        88 + 0.5 * np.sin(2 * np.pi * 1.25 * t),
    ])
    for method in ["pos", "chrom", "green"]:
        pulse = process_region(rgb, fps, method)
        assert pulse.bpm == pytest.approx(75, abs=4)
        assert pulse.peak_power_fraction > 0.15


def test_invalid_methods_and_missing_data():
    with pytest.raises(ValueError):
        process_region(np.ones((200, 3)), 15, "not_a_method")
    with pytest.raises(ValueError):
        process_region(np.full((200, 3), np.nan), 15, "pos")


def test_short_or_noisy_video_is_inconclusive():
    n = 150
    p = process_region(np.column_stack([np.ones(n) * 155, np.ones(n) * 110, np.ones(n) * 87]), 15)
    summary = summarize_reliability({"a": p}, coverage=0.4, duration_s=9,
                                    median_motion=0.1, brightness_variation=0.12,
                                    multiple_faces=False)
    assert summary["status"] == "inconclusive"
    assert summary["experimental_quality_index"] < 0.6


def test_long_tracking_gap_forces_inconclusive():
    t = np.arange(300) / 15
    rgb = np.column_stack([155 + np.sin(2 * np.pi * t),
                           115 + 3 * np.sin(2 * np.pi * t),
                           88 + np.sin(2 * np.pi * t)])
    pulse = process_region(rgb, 15)
    status = summarize_reliability({"left": pulse, "right": pulse, "forehead": pulse},
                                   coverage=0.95, duration_s=20, median_motion=0,
                                   brightness_variation=0, multiple_faces=False,
                                   longest_missing_run_seconds=1.0)
    assert status["status"] == "inconclusive"
    assert any("missing" in message for message in status["warnings"])
