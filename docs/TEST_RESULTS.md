# Test status: initial verification, November 27, 2026

- Python 3.13.5 in the build environment.
- `python -m pytest -q`: **7 passed**.
- `python -m pulseproof demo`: succeeded; recovered approximately 75 bpm from the deliberately generated synthetic color signal.
- `python -m pulseproof compression reports/demo/synthetic_pulse_demo.mp4 --out reports/demo/compression --face-box 80,45,160,170 --crfs 18,38`: succeeded; wrote comparisons at both H.264 compression levels.
- `python -m compileall -q pulseproof app.py`: passed syntax compilation.
- `python -m pulseproof check-manifest data/manifest_example.csv`: passed structure checks (does not verify source video files or license permissions).
- **Not yet tested:** Streamlit app end-to-end, actual Mac installation, real face footage, any real/fake classifier, data-grounded detection performance or real compression robustness. The build environment cannot download the optional Streamlit package, so the app was syntax-checked only.

These are engineering tests, not a scientific validation of deepfake detection.
