# PulseProof implementation roadmap

## Implemented in v0.1 (research prototype; subject to verification)

- [x] Modular RGB trace extraction with cheek/forehead rectangular ROIs, Haar detection, temporal box smoothing, optional manual box
- [x] POS and CHROM windowed baselines, plus green-channel control
- [x] Butterworth frequency filtering, Welch power spectra, candidate BPM per region
- [x] Experimental reliability index and explicit inconclusive outcome
- [x] Transparent evidence in JSON, CSV and three plots
- [x] Re-encode at H.264 CRF 18/28/38 and compare outputs
- [x] Manifest structure and subject/source-video split-leakage checks
- [x] Batch processing, automated synthetic-signal tests
- [x] Optional Streamlit local upload interface

## Important: not implemented / not scientifically established

- [ ] Landmark-quality skin tracking/segmentation; Haar rectangles are provisional
- [ ] Sensor-verified heart rate ground truth and method accuracy
- [ ] Benchmarked, threshold-calibrated detection reliability
- [ ] Trained **real/fake classifier** (no current authenticity verdict)
- [ ] Proven cross-dataset or unseen-generator generalization
- [ ] Proven compression robustness (experiment harness exists; results needed)
- [ ] Interpretable model feature attribution, if later classifier is developed
- [ ] Dataset consent, terms, and fairness audit

## Proposed milestones

1. **Foundation:** install/run and test on a consented real face clip; examine `signals.csv` and plots.
2. **Region stabilization:** add MediaPipe or another maintained, licensed landmark detector, ROI skin masking, motion/error handling.
3. **Empirical baseline:** acquire approved datasets; compare rPPG estimation to pulse sensors and published baselines.
4. **Quality evaluation:** determine threshold/error tradeoffs using held-out validation data; include quality–coverage curves.
5. **Classification:** train simple interpretable models with leave-subject-out / leave-generator-out testing.
6. **Generalization and compression:** benchmark and publish failure cases and reproducible results.
