import csv
import json

from pulseproof.demo import DEMO_BOX, make_demo
from pulseproof.pipeline import analyze_video


def test_demo_pipeline_creates_evidence(tmp_path):
    video = make_demo(tmp_path / "sample.mp4", seconds=14)
    out = tmp_path / "report"
    report = analyze_video(video, out, face_box=DEMO_BOX)
    assert report["analysis_type"] == "exploratory_rppg_not_deepfake_classification"
    assert set(report["regions"]) == {"left_cheek", "right_cheek", "forehead"}
    assert report["video"]["face_coverage"] == 1.0
    assert report["reliability"]["estimated_bpm_median"] is not None
    for filename in ["report.json", "signals.csv", "rgb_traces.png", "pulse_traces.png", "pulse_spectrum.png"]:
        assert (out / filename).stat().st_size > 20
    assert json.loads((out / "report.json").read_text())["version"] == "0.1.0"
    with (out / "signals.csv").open() as handle:
        assert len(list(csv.reader(handle))) > 100
