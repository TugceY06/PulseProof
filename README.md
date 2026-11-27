# PulseProof v0.1 — physiological video signal analysis

> **Research prototype, not a validated deepfake detector or medical heart-rate monitor.** A detectable facial pulse pattern does **not** prove a clip is real, and a weak/absent pulse does **not** prove a clip is fake.

PulseProof analyzes video using remote photoplethysmography (rPPG). It extracts pixel colors from three face regions; estimates a pulse-related oscillation with POS, CHROM, or a green-channel baseline; estimates candidate heart rates; and produces plots plus a **reliability-aware, inconclusive-capable** assessment. It also includes H.264 compression experiments and a leakage-aware dataset manifest validator.

## Start here — Mac setup (no prior Python experience required)

**1. Download** the PulseProof_v0.1.zip attachment and double-click to unzip. Drag the resulting `PulseProof_v0.1` folder to your **Desktop** (or another location you choose).

**2. Open Terminal** (Spotlight search `Terminal`). Type `cd ` (including the space), **drag the unzipped folder** from Finder onto the Terminal window to paste its path, and press Return. You should now be *inside* the project directory.

**3. Check Python:**

```bash
python3 --version
```

If Python is missing, or older than 3.11, install Python 3.12 from https://www.python.org/downloads/ and then use `python3.12` instead of `python3` in the creation command below. Python 3.11–3.13 are recommended.

**4. Create your own isolated Python environment:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

The prompt usually begins with `(.venv)` after activation. This keeps dependencies away from your other projects.

**5. Install dependencies:**

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-ui.txt
```

**6. Verify that the project runs:**

```bash
python -m pytest -q
python -m pulseproof demo
```

The `demo` command **generates a synthetic color-oscillation clip**, then processes it with a manually specified bounding box. It is an engineering pipeline check, **not** a deepfake test. You should see a new folder `reports/demo/analysis` containing JSON, CSV, and PNG plots.

**7. Launch the optional visual interface:**

```bash
python -m streamlit run app.py
```

Open the local URL Terminal prints (typically http://localhost:8501). Choose a video you have permission to analyze; click **Analyze video**. This is **local processing**, not a cloud-hosted authenticity checker. Use **Control+C** in Terminal to stop the app.

### Analyze an actual video from Terminal

Record a 20–40-second face-forward clip in even lighting using QuickTime on your Mac, save it to Downloads, and run (replace the path):

```bash
python -m pulseproof analyze "$HOME/Downloads/my_video.mov" --out reports/my_first_video
```

Then inspect `reports/my_first_video/report.json`, `rgb_traces.png`, `pulse_traces.png`, `pulse_spectrum.png`, and `signals.csv`. Face detection uses OpenCV's Haar face detector: it is basic and may miss faces under motion, occlusion, angle, low resolution, or some lighting conditions. Use the report's face-coverage metric to diagnose failures.

Manual bounding box for *controlled* videos only (x, y, width, height in pixels):

```bash
python -m pulseproof analyze "reports/demo/synthetic_pulse_demo.mp4" --out reports/manual_test --face-box 80,45,160,170
```

**If Terminal says `No module named pulseproof`,** ensure you are inside the extracted project folder, not inside its `pulseproof/` subdirectory.

**If Terminal says `No module named streamlit`,** verify the environment is active and install the UI requirements again. If your Mac's Python version causes install errors, use Python 3.12 in a new `.venv`.

## What the output means

| Output | Meaning |
|---|---|
| `measurable_pulse_pattern` | Heuristic checks passed for a repeated, region-consistent color oscillation in the candidate pulse band. **Not an authenticity verdict.** |
| `inconclusive` | Insufficient evidence under the current thresholds. **Not a fake verdict.** |
| `experimental_quality_index` | Uncalibrated 0–1 heuristic from spectral concentration, regional frequency agreement, face coverage, and motion. **Not a probability.** |
| `estimated_bpm_median` | Median candidate frequency from usable facial regions. **Not a medically validated heart rate.** |

The method samples at about 15 frames per second and measures 42–180 bpm candidate rates. Reliability thresholds are **experimental**, not trained or calibrated on benchmark data. Rolling-shutter artifacts, interpolation, common illumination flicker, pulse-like compression patterns, and other confounds can produce misleading periodic signals.

## CLI reference

```bash
python -m pulseproof --help
python -m pulseproof analyze my_video.mp4 --method pos --out reports/example
python -m pulseproof analyze my_video.mp4 --method chrom --out reports/chrom
python -m pulseproof compression my_video.mp4 --out reports/compression
python -m pulseproof check-manifest data/manifest_example.csv
python -m pulseproof batch --manifest data/my_manifest.csv --out reports/benchmark
```

For **compression testing**, install FFmpeg on macOS with `brew install ffmpeg` (requires Homebrew from https://brew.sh/), then run `python -m pulseproof compression your_video.mp4`. The command creates H.264 versions at CRF 18, 28 and 38, analyzes each, and writes `compression_comparison.json`. CRF is the codec quality parameter, not a measure of authenticity. Re-encoding may alter timing and content characteristics, so these experiments are descriptive until controlled benchmarking is established.

For **dataset experiments**, copy `data/manifest_example.csv` into `data/my_manifest.csv`, replace placeholders with actual video paths and **verified license terms**, and fill in labels and subject IDs. Run `check-manifest` first. Videos from the same subject or the same original source may not cross `train`, `val` or `test` splits (within the same dataset). The batch command extracts features and signals; it **does not train or evaluate a real/fake classifier yet**. Comparing results across groups is only meaningful when data acquisition conditions and demographics are considered.

## Project architecture

```text
app.py                       Optional local upload interface
pulseproof/video.py          Video reading, face detection, cheek/forehead RGB
pulseproof/signal.py         POS/CHROM/green, bandpass, spectrum, quality checks
pulseproof/pipeline.py       Connect the stages and handle invalid regions
pulseproof/report.py         JSON, time series CSV, and three evidence plots
pulseproof/benchmark.py      Dataset leak checks, batch feature extraction, H.264 comparison
pulseproof/cli.py            Terminal commands
pulseproof/demo.py           Synthetic engineering test generator
tests/                       Automated tests
```

## Research foundations and attribution

- POS: Wang, den Brinker, Stuijk & de Haan, *Algorithmic Principles of Remote PPG* (IEEE TBME, 2017). DOI: https://doi.org/10.1109/TBME.2016.2609282
- CHROM: de Haan & Jeanne, *Robust Pulse Rate From Chrominance-Based rPPG* (IEEE TBME, 2013). DOI: https://doi.org/10.1109/TBME.2013.2266196
- Review framework: pyVHR (Boccignone et al. / research framework), https://pmc.ncbi.nlm.nih.gov/articles/PMC9044207/
- Signal processing: https://docs.scipy.org/doc/scipy/reference/signal.html

Our pipeline code is written for this repository and does not import proprietary FakeCatcher code. **Original POS/CHROM algorithms are prior art; the use of reliability and robustness analyses is not automatically novel.** Prior-art comparison, controlled datasets, and scientific validation are required before claiming research novelty or detection accuracy.

## Next research milestones

1. Replace provisional rectangular/Haar skin sampling with landmark-aligned, skin-masked, motion-stabilized ROIs.
2. Verify POS/CHROM against independent rPPG ground truth (e.g. synchronized pulse-oximetry) with subject-level separation.
3. Evaluate pulse estimates across real and manipulated clips with same-source controls; measure false negatives, false positives, and subgroup performance.
4. Add a real/fake classifier **only after** dataset review, feature analysis, and locked test splits; calibrate abstention on validation data.
5. Run controlled compression, illumination, face motion, and generator-family-out benchmarks; include dataset provenance and confidence intervals.

## Privacy and ethics

Process only footage with permission. The app processes uploaded footage locally in a temporary directory; the CLI writes an analysis report under `reports/`. Video content may be sensitive. Avoid storing facial video in public GitHub repositories, and verify dataset access restrictions before use. Do not use PulseProof for identity verification, medical diagnosis, legal conclusions, or accusations of fabrication.
