"""Optional local Streamlit UI. Run: streamlit run app.py"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

from pulseproof.pipeline import analyze_video

st.set_page_config(page_title="PulseProof", page_icon="🫀", layout="wide")
st.title("PulseProof | Physiological Video Evidence")
st.caption("Version 0.1 · local research prototype · does not verify authenticity")
st.warning("A measurable pulse pattern does NOT prove a video is genuine; an absent pattern does NOT prove it is fake.")
upload = st.file_uploader("Select a consenting-subject video (MP4, MOV, AVI)", type=["mp4", "mov", "avi", "m4v"])
method = st.selectbox("Pulse extraction method", ["pos", "chrom", "green"], help="POS is the default baseline")
seconds = st.slider("Maximum seconds to analyze", 12, 90, 45, 3)
if upload and st.button("Analyze video", type="primary"):
    with st.spinner("Processing video locally..."):
        with tempfile.TemporaryDirectory(prefix="pulseproof_") as tmp:
            source = Path(tmp) / Path(upload.name).name
            source.write_bytes(upload.getvalue())
            output = Path(tmp) / "analysis"
            try:
                result = analyze_video(source, output, method=method, max_seconds=seconds)
                r = result["reliability"]
                st.subheader("Physiological signal assessment")
                st.metric("Result", "Measurable pulse pattern" if r["status"] == "measurable_pulse_pattern" else "Inconclusive")
                cols = st.columns(3)
                cols[0].metric("Exploratory quality index", f"{r['experimental_quality_index']:.2f} / 1.00")
                cols[1].metric("Regional frequency agreement", f"{r['regional_peak_agreement'] * 100:.0f}%")
                cols[2].metric("Candidate pulse rate", f"{r['estimated_bpm_median']} bpm" if r["estimated_bpm_median"] else "Unavailable")
                st.caption("The quality index is an uncalibrated research heuristic, not a probability of authenticity.")
                for warning in r["warnings"]:
                    st.info(warning)
                for name, caption in [("rgb_traces.png", "Raw RGB traces"),
                                      ("pulse_traces.png", "Estimated pulse signals"),
                                      ("pulse_spectrum.png", "Pulse-frequency spectra")]:
                    st.subheader(caption)
                    st.image(str(output / name), use_container_width=True)
                st.download_button("Download JSON report", data=json.dumps(result, indent=2),
                                   file_name="pulseproof_report.json", mime="application/json")
                st.download_button("Download signal measurements (CSV)",
                                   data=(output / "signals.csv").read_bytes(),
                                   file_name="pulseproof_signals.csv", mime="text/csv")
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Analysis failed: {exc}")
