import csv
import pytest

from pulseproof.benchmark import MANIFEST_FIELDS, validate_manifest


def _write_manifest(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_cross_split_subject_leakage_rejected(tmp_path):
    path = tmp_path / "manifest.csv"
    base = {key: "" for key in MANIFEST_FIELDS}
    first = {**base, "video_path": "one.mp4", "label": "real", "subject_id": "x",
             "source_dataset": "set1", "split": "train"}
    second = {**first, "video_path": "two.mp4", "label": "fake", "split": "test"}
    _write_manifest(path, [first, second])
    with pytest.raises(ValueError, match="Data leakage"):
        validate_manifest(path)


def test_manifest_allows_distinct_subjects(tmp_path):
    path = tmp_path / "manifest.csv"
    base = {key: "" for key in MANIFEST_FIELDS}
    rows = [{**base, "video_path": "a.mp4", "label": "real", "subject_id": "x", "source_dataset": "set1", "split": "train"},
            {**base, "video_path": "b.mp4", "label": "fake", "subject_id": "y", "source_dataset": "set1", "split": "test"}]
    _write_manifest(path, rows)
    assert len(validate_manifest(path)) == 2
