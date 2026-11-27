"""Cross-dataset preparation and controlled compression-degradation comparisons."""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

from .pipeline import analyze_video

MANIFEST_FIELDS = ["video_path", "label", "subject_id", "source_video_id", "source_dataset",
                   "manipulation_family", "split", "license", "codec", "notes"]


def validate_manifest(path: str | Path) -> list[dict]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(MANIFEST_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Dataset manifest is missing columns: " + ", ".join(sorted(missing)))
        rows = list(reader)
    if not rows:
        raise ValueError("Dataset manifest contains no rows")
    seen = {}
    for index, row in enumerate(rows, start=2):
        if row["split"] not in ("train", "val", "test"):
            raise ValueError(f"Row {index}: split must be train, val or test")
        if row["label"] not in ("real", "fake"):
            raise ValueError(f"Row {index}: label must be real or fake")
        if not row["video_path"]:
            raise ValueError(f"Row {index}: video_path is required")
        for field in ("subject_id", "source_video_id"):
            if row[field]:
                # Subject IDs are scoped to dataset to avoid collisions across sources.
                key = (row["source_dataset"], field, row[field])
                if key in seen and seen[key] != row["split"]:
                    raise ValueError(f"Data leakage: {key} appears in multiple splits")
                seen[key] = row["split"]
    return rows


def run_batch(manifest: str | Path, out: str | Path, method="pos", max_seconds=45):
    rows = validate_manifest(manifest)
    manifest, out = Path(manifest), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result_rows = []
    for i, row in enumerate(rows):
        source = Path(row["video_path"])
        if not source.is_absolute():
            source = manifest.parent / source
        item = dict(row)
        try:
            report = analyze_video(source, out / f"video_{i:04d}", method=method, max_seconds=max_seconds)
            item.update({
                "status": report["reliability"]["status"],
                "quality_index": report["reliability"]["experimental_quality_index"],
                "estimated_bpm": report["reliability"]["estimated_bpm_median"],
                "face_coverage": report["video"]["face_coverage"],
                "error": "",
            })
        except (OSError, ValueError, RuntimeError) as exc:
            item.update({"status": "error", "quality_index": "", "estimated_bpm": "",
                         "face_coverage": "", "error": str(exc)})
        result_rows.append(item)
    fields = MANIFEST_FIELDS + ["status", "quality_index", "estimated_bpm", "face_coverage", "error"]
    with (out / "batch_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result_rows)
    return result_rows


def run_compression(video: str | Path, out: str | Path, crfs=(18, 28, 38),
                    method="pos", max_seconds=45, face_box=None) -> dict:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg not found. Install with: brew install ffmpeg")
    video, out = Path(video), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    baseline = analyze_video(video, out / "original", method=method, max_seconds=max_seconds, face_box=face_box)
    results["original"] = {"quality": baseline["reliability"]["experimental_quality_index"],
                           "status": baseline["reliability"]["status"],
                           "bpm": baseline["reliability"]["estimated_bpm_median"],
                           "face_coverage": baseline["video"]["face_coverage"]}
    for crf in crfs:
        if crf < 0 or crf > 51:
            raise ValueError("H.264 CRF must be between 0 and 51")
        encoded = out / f"h264_crf_{crf}.mp4"
        command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
                   "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                   "-pix_fmt", "yuv420p", str(encoded)]
        proc = subprocess.run(command, capture_output=True, text=True, check=False)
        if proc.returncode:
            raise RuntimeError(f"FFmpeg failed at CRF {crf}: {proc.stderr.strip()[:500]}")
        report = analyze_video(encoded, out / f"crf_{crf}", method=method,
                               max_seconds=max_seconds, face_box=face_box)
        results[f"crf_{crf}"] = {
            "quality": report["reliability"]["experimental_quality_index"],
            "status": report["reliability"]["status"],
            "bpm": report["reliability"]["estimated_bpm_median"],
            "face_coverage": report["video"]["face_coverage"],
            "encoded_file_bytes": encoded.stat().st_size,
        }
    payload = {"note": "CRF increases imply stronger H.264 compression; this is not a deepfake accuracy test",
               "conditions": results}
    (out / "compression_comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload
