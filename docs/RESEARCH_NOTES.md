# Research notes — decisions and scientific caveats

**Research question:** Can a video deepfake detector make better decisions by measuring *when* pulse-related evidence is trustworthy and abstaining under realistic degradation?

**Baseline algorithms:** POS, CHROM; reproduce independently and attribute original papers. Their presence is not a novelty claim.

**Signal validity:** POS/CHROM produce a visual color oscillation associated with rPPG in some controlled videos. A spectral peak in the expected physiological band is not proof of a biological heart pulse. Regular lighting variation, head motion, codecs, color correction and generators can produce or suppress periodic traces. Face detection itself can be nonuniform across skin tones/lighting.

**Quality score is deliberately labeled uncalibrated.** Weighting and threshold choices are transparent heuristics only; they must be recalibrated using video-level validation sets with independent ground truth. Never interpret 0.8 quality as an 80% chance of authenticity.

**Testing plan:** keep identities and source videos out of multiple train/val/test splits. Record per-clip codec, duration, face visibility, sensor/source availability, lighting, quality. Cross-dataset performance alone is not sufficient unless subjects/manipulation sources/protocol differ appropriately. Test false positives on poor-quality authentic footage.

**Ethical limits:** consent; do not publish raw faces in GitHub; dataset license verification; no individual allegations; no medical/forensic/legal validity claim.
