# Benchmarks

Hardware: RTX 3090 (24 GB). Numbers are from single runs, not averages.

## Detection and tracking (2026-12-05, re-run 2026-12-15 with `agnostic_nms`)

Setup: `yolo11m.pt` + ByteTrack (ultralytics 8.4.226, default `bytetrack.yaml`), `imgsz=1280`, `agnostic_nms=True`, classes person / bicycle / car / motorcycle / bus / truck, one frame at a time (`stream=True`), tracks under 1 s dropped. Speed is video seconds processed per wall-clock second, measured around tracking only (excludes model load and the SQLite write).

| Clip | Length | Sample rate | NMS | Speed | Tracks kept (of total) | Tracks per class |
|---|---|---|---|---|---|---|
| `VIRAT_S_000200_00_000100_000171` | 70 s | 5 fps | agnostic | 11.6× | 14 (of 16) | person 8, car 5, truck 1 |
| `VIRAT_S_000200_03_000657_000899` | 241 s | 5 fps | agnostic | 14.9× | 50 (of 57) | car 21, person 21, truck 8 |
| `VIRAT_S_000200_00_000100_000171` | 70 s | 5 fps | per class | 12.5× (9.5× cold) | 15 (of 17) | person 8, car 6, truck 1 |
| `VIRAT_S_000200_00_000100_000171` | 70 s | 10 fps | per class | 7.5× | 19 | person 12, car/truck 7 |
| `VIRAT_S_000200_03_000657_000899` | 241 s | 5 fps | per class | 14.1× | 54 (of 65) | car 23, person 21, truck 10 |

**VRAM** (241 s clip): `nvidia-smi` showed about 1.6 GiB in use before the run and a peak of about 2.4 GiB during it, so about **0.8 GiB** for the indexer, including the CUDA context. This was the same in both runs. PyTorch's own peak allocation was 0.30 GiB.

**Projection:** the 76 min of scene 0002 at about 14× is about 5–6 min of tracking.

**Tracking quality** (by eye on the overlays, plus the DB):
- Parked cars keep one ID for the whole clip: 4 of 4 in the 70 s clip, 5 of 5 in the 241 s clip.
- People fragment: 8 person tracks for 2 real people at 5 fps, and 12 at 10 fps (D12).
- Per-class NMS turned one van into a car track and a truck track at the same time (241 s clip, 64 s). Agnostic NMS fixes this (D16).
