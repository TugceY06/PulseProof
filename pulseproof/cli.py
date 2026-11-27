"""Command line interface: python -m pulseproof ..."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import run_batch, run_compression, validate_manifest
from .demo import DEMO_BOX, make_demo
from .pipeline import analyze_video


def _box(value: str):
    try:
        parsed = tuple(int(x.strip()) for x in value.split(","))
        if len(parsed) != 4 or parsed[2] <= 0 or parsed[3] <= 0:
            raise ValueError
        return parsed
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected x,y,width,height; e.g. 80,45,160,170") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pulseproof", description="Exploratory pulse-signal video analyzer")
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="Extract face-region pulse evidence from a video")
    a.add_argument("video", help="Path to .mp4/.mov or other OpenCV-supported video")
    a.add_argument("--out", default="reports/analysis")
    a.add_argument("--method", choices=["pos", "chrom", "green"], default="pos")
    a.add_argument("--max-seconds", type=float, default=45)
    a.add_argument("--sample-fps", type=float, default=15)
    a.add_argument("--face-box", type=_box, default=None,
                   help="Manual box x,y,width,height for controlled testing; bypasses detection")
    d = sub.add_parser("demo", help="Create a synthetic pulse test video and analyze it")
    d.add_argument("--out", default="reports/demo")
    b = sub.add_parser("batch", help="Analyze a labeled dataset manifest (no classifier yet)")
    b.add_argument("--manifest", required=True)
    b.add_argument("--out", default="reports/batch")
    b.add_argument("--method", choices=["pos", "chrom", "green"], default="pos")
    check = sub.add_parser("check-manifest", help="Check label/split structure and leakage")
    check.add_argument("manifest")
    c = sub.add_parser("compression", help="Re-encode video at H.264 quality levels and compare signals")
    c.add_argument("video")
    c.add_argument("--out", default="reports/compression")
    c.add_argument("--crfs", default="18,28,38")
    c.add_argument("--method", choices=["pos", "chrom", "green"], default="pos")
    c.add_argument("--max-seconds", type=float, default=45)
    c.add_argument("--face-box", type=_box, default=None)
    args = parser.parse_args(argv)
    if args.command == "analyze":
        report = analyze_video(args.video, args.out, method=args.method,
                               max_seconds=args.max_seconds, sample_fps=args.sample_fps,
                               face_box=args.face_box)
        print(json.dumps({"report": str(Path(args.out) / "report.json"),
                          "reliability": report["reliability"]}, indent=2))
    elif args.command == "demo":
        out = Path(args.out)
        sample = make_demo(out / "synthetic_pulse_demo.mp4")
        report = analyze_video(sample, out / "analysis", face_box=DEMO_BOX)
        print(json.dumps({"demo_video": str(sample), "report": str(out / "analysis" / "report.json"),
                          "reliability": report["reliability"]}, indent=2))
    elif args.command == "batch":
        results = run_batch(args.manifest, args.out, method=args.method)
        print(f"Analyzed {len(results)} manifest entries. Results: {args.out}/batch_results.csv")
    elif args.command == "check-manifest":
        print(f"Manifest columns/labels/split checks passed (not dataset rights/file existence): {len(validate_manifest(args.manifest))} entries")
    elif args.command == "compression":
        crfs = tuple(int(x.strip()) for x in args.crfs.split(","))
        results = run_compression(args.video, args.out, crfs=crfs, method=args.method,
                                  max_seconds=args.max_seconds, face_box=args.face_box)
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
