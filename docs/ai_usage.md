# AI usage log

An AI coding assistant (Claude Code) was used throughout. All key decisions (data split, architecture,
metrics, label policy) were made by me; the assistant proposed options, wrote code and ran commands.
Every step was reviewed before moving on.

| Date | Step | What the assistant did | What I did / checked |
|---|---|---|---|
| 2026-12-02 | Environment + repo skeleton | Checked tooling (GPU driver, Python, git, ffmpeg); created venvs, picked the PyTorch CUDA wheel, pinned versions; diagnosed a label-studio / sentry-sdk 3.x startup crash and pinned `sentry-sdk<3`; counted params of `tiny_p2p4.yaml` vs yolo11n; wrote `configs/clips.yaml`, `scripts/check_clips.py`, `.gitignore`, doc stubs | Chose Python 3.12 instead of 3.11, explicit file -> ID mapping, separate Label Studio env; provided `configs/tiny_p2p4.yaml`; reviewed outputs |
| 2026-12-02 | Frames + eval range check | Wrote `extract_frames.py`, `src/geometry.py`, `eval_range_check.py`, `start_label_studio.ps1`; ran extraction and the coverage check; inspected sample frames and flagged that the eval clip has no 200-400 m vehicles | Decided the distance formula (long-side FOV = 72 deg) before any range numbers; reviewed histogram and samples |
| 2026-12-02 | Range coverage + split | Wrote `range_check.py` (generalised coverage check), ran it on all clips and two candidates, inspected samples, pointed out false positives, the thin 200-400 m coverage of val clip D and the oblique-foreshortening bias; added trim support, re-extracted frames | Chose eval2 (Pexels 39626813, 0-12 s), moved val from D to B, defined the `vehicle` class, decided not to correct foreshortening |
| 2026-12-02 | Auto-labelling pilot | Corrected the foreshortening estimate with a car-height model; wrote `autolabel.py` (shared tiling + IoS-NMS for yolo11x and OWLv2) and `autolabel_pilot_report.py` (overlays, far crops, counts per band/threshold, time projection); fixed an OOM by chunking tile batches; ran the pilot on 32 train/val frames | Defined both labelers, queries, slicing and score floor; reviews overlays and chooses per-model thresholds |
