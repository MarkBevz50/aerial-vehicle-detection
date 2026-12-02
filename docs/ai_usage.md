# AI usage log

An AI coding assistant (Claude Code) was used throughout. All key decisions (data split, architecture,
metrics, label policy) were made by me; the assistant proposed options, wrote code and ran commands.
Every step was reviewed before moving on.

| Date | Step | What the assistant did | What I did / checked |
|---|---|---|---|
| 2026-12-02 | Environment + repo skeleton | Checked tooling (GPU driver, Python, git, ffmpeg); created venvs, picked the PyTorch CUDA wheel, pinned versions; diagnosed a label-studio / sentry-sdk 3.x startup crash and pinned `sentry-sdk<3`; counted params of `tiny_p2p4.yaml` vs yolo11n; wrote `configs/clips.yaml`, `scripts/check_clips.py`, `.gitignore`, doc stubs | Chose Python 3.12 instead of 3.11, explicit file -> ID mapping, separate Label Studio env; provided `configs/tiny_p2p4.yaml`; reviewed outputs |
