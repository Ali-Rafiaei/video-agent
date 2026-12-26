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

## Full index of scene 0002 (2026-12-20)

`uv run python -m vagent.ingest.build_index`, all 31 clips (75.4 min). 3 clips were already tracked from earlier tests, so stage 1 covered 28.

| Stage | Videos | Wall time | Speed | Peak VRAM (PyTorch) |
|---|---|---|---|---|
| 1, detection + tracking | 28 (69.5 min of video) | 307 s | 13.6× overall (12.8–14.5× per clip, about 70 frames/s) | 0.30 GiB |
| 2, zone and stationary events | 28 | 4 s | CPU only | — |
| 3, SigLIP 2 embeddings, 1 fps | 31 (4,534 frames) | 27 s for 28 clips | about 155 frames/s including decoding | 0.95 GiB |
| **Total** | 31 | **339 s** | | |
| Second run (nothing to do) | 0 | **1.3 s** | no model loaded | — |

`nvidia-smi` wasn't captured during this run. The earlier tracking measurement (0.8 GiB including the CUDA context) is the reference.

After `track_zones` was added to stage 2 (D21), `events --redo` on all 31 clips takes 5.5 s and writes 3,111 zone visits for 1,819 tracks. The event counts are unchanged.

The 5–6 min projection for tracking held: 307 s.

**Index on disk:** `index.db` 89.4 MB, `chroma/` 21.2 MB.

**What's in it:**
- 1,988 tracks: car 1,177, person 687, truck 110, bus 8, bicycle 5, motorcycle 1. That's 591,299 boxes.
- 1,953 events: 852 stationary, 546 zone_enter, 555 zone_exit.
- 4,534 frame vectors.

**Person fragmentation, at full scale (D12):** 687 person tracks is far more than the number of real people. The worst clip, `VIRAT_S_000206_07_001501_001600`, has 25 person tracks per minute. 19 person tracks are stationary for over 60 s, and at least one of those (the pay station, see `later.md`) is a fixed object.

## Text search over frames (2026-12-20)

SigLIP 2 (`google/siglip2-base-patch16-224`), 4,534 frames of scene 0002 at 1 fps, top 3 per query, judged by eye. The thumbnails are in `data/debug/search/` (gitignored, D20).

| Query | Top 3 (video, t) | Scores | Verdict |
|---|---|---|---|
| a person opening a car trunk | `000203_07` 0 s, `000202_00` 739 s, `000203_07` 99 s | 0.059–0.058 | ✗ 0 of 3 |
| a white van | `000203_07` 97, 95, 96 s | 0.071–0.069 | ✓ 3 of 3: one white box truck, three neighbouring seconds |
| someone carrying a box | `000206_07` 33 s, `000202_00` 739 s, `000202_00` 372 s | 0.050–0.049 | ✗ 0 of 3 |
| a person on a bicycle | `000201_00` 12, 10 s, `000201_01` 122 s | 0.081–0.073 | ✓ 2 of 3 (third wrong) |
| an empty parking lot | `000200_00` 2, 4, 1 s | 0.155–0.154 | ✓ the emptiest recording (the lot is never fully empty) |

**3 of 5 queries sensible**, which is exactly the Day 15 bar.
- **Large, whole-frame things work:** a box truck, a bicycle, how full the lot is.
- **Small people doing things fail:** a trunk being opened, a box being carried. A ~20 px person becomes ~6 px in the 224×224 input, so the action isn't visible to the model.

So search can propose candidates for vehicles and scenes, but actions need the tracks/events tools or a VLM on the clip (Day 17). The trunk and box queries share a hit (`000202_00` 739 s), which suggests a generic "people near cars" frame rather than the action.

**Near-duplicate hits:** for 2 of the 5 queries, all three hits are neighbouring seconds of one moment. Fixed on 2026-12-23 with temporal NMS in the `search_frames` tool (D22): "a white van" now returns `000203_07` 97 s, `000202_00` 651 s (a white minibus) and `000203_04` 71 s (a pickup with a white cover), all reasonable matches for the query. "An empty parking lot" now returns 2, 9 and 47 s of `000200_00`.

## Tool latency (2026-12-23)

`call_tool` on the full index, warm (second call), RTX GPU for the SigLIP text encoder. The Day 16 budget is 200 ms per call. `test_tool_answers_in_under_200_ms` checks it on every test run.

| Tool | Call | Warm time |
|---|---|---|
| `list_videos` | all 31 videos with zones | under 82 ms (82 ms is the cold first call, including opening the DB and reading the zone files) |
| `search_frames` | "a white van", top 3, all videos | 3.6 ms (first call 5.6 s: loads SigLIP 2) |
| `query_tracks` | cars in `parking_row_d` | 7 ms |
| `query_events` | stationary ≥ 60 s in `parking_lot` | 6 ms |
| `get_track_timeline` | 918 detections downsampled to 50 | 4 ms |
| `inspect_clip` | stub until Day 17 | under 1 ms |

## inspect_clip accuracy, 10 clips (2026-12-25)

Qwen3-VL-8B-Instruct-FP8 on vLLM 0.35.0 (D24), RTX 3090. 8 frames per clip at 448 px on the long side, explanation-first JSON (D25), temperature 0. `scripts/eval_inspect_clip.py --seed 0`. There are 5 ground-truth events, and each is paired with a window of the same length and the same question in which no annotated event overlaps. Ground truth is used only to choose the clips and score the answers. All 10 annotations were checked by eye and are correct.

| # | Clip, window | Question | Truth | Answer | Note from checking the video |
|---|---|---|---|---|---|
| 1 | `000202_00` 345.7–353.2 s | getting out of a vehicle | yes | no ✗ | person in white leaving a white vehicle; box 77×44 px at full resolution |
| 2 | `000200_01` 8.9–16.4 s | getting out of a vehicle | no | yes ✗ | **hallucinated**: says a red car stops and someone gets out; the only red vehicle is a tractor passing on the road |
| 3 | `000202_00` 455.4–464.3 s | getting out of a vehicle | yes | yes ✓ | the largest event: 6 people get out of 3 cars |
| 4 | `000201_05` 120.3–129.2 s | getting out of a vehicle | no | no ✓ | |
| 5 | `000205_02` 143.5–149.1 s | getting into a vehicle | yes | no ✗ | the person is mostly hidden by the car within the padded window; the approach happens earlier |
| 6 | `000203_08` 23.4–29.0 s | getting into a vehicle | no | no ✓ | |
| 7 | `000202_00` 13.9–18.2 s | opening a trunk | yes | no ✗ | small person, partly hidden; box 57×42 px |
| 8 | `000203_06` 7.7–12.0 s | opening a trunk | no | no ✓ | |
| 9 | `000200_04` 375.1–390.8 s | carrying an object | yes | no ✗ | VIRAT counts backpacks and a stack of papers as "carrying"; the model looked for objects in hand |
| 10 | `000206_09` 27.9–43.6 s | carrying an object | no | unclear ✗ | a cyclist, and a person with a backpack entering at about 44 s, just after the window |

**Accuracy 4/10** (positives 1/5, negatives 3/5, 1 unclear). Median latency 1.4 s per call, including frame extraction (range 1.2–3.2 s). GPU memory while serving: 17.8 of 24.6 GB in total, of which vLLM uses 15.5 GB.

**Why it fails, from checking the videos:**
- **The actions are tiny.** The annotated people are about 60–80 × 30–45 px at full resolution, so about 25×15 px in the 448 px frames we send. The one positive it got right is the largest, closest event.
- **The question is ambiguous** for "carrying an object": the dataset's definition includes backpacks.
- **One window started too late** to show the person approaching the car (clip 5).
- **One clear hallucination** (clip 2): the model "saw" the event it was asked about.

### Follow-up runs: higher resolution and more padding (2026-12-25)

Two changes were tried on the reasoning above, then measured on seed 0 and on a fresh seed 1:
- frames at full resolution (1280×720, about 920 tokens per frame instead of about 112)
- 3 s padding instead of 1 s for getting into or out of a vehicle, so the walk to or from the car is in the window

The first seed-0 padding runs were invalid: the eval drew positives and negatives from one random stream, so a different padding changed which positive events were picked (see `bugs.md`). The resolution comparison used identical clips and stands. The padding runs below use the fixed selection, in which only the window lengths differ.

| Comparison (same clips) | Seed 0 | Seed 1 | Median latency |
|---|---|---|---|
| 448 px vs 1280 px, both pad 3 (old selection) | 6/10 vs 6/10 | 5/10 vs 5/10 | 1.4 s vs **4.1 s** |
| pad 1 vs pad 3, both 448 px (fixed selection) | 4/10 vs 4/10 | 3/10 vs 3/10 | 1.4 s vs 1.4 s |

**Neither change helped.** At 1280 px individual answers moved in both directions, and the seed-0 tractor hallucination came back. Repeating a clip with the same window and settings gave identical answers and confidences in every case checked, so the run-to-run differences come from which clips were sampled, not from the model.

**Overall:** about 40% on a balanced yes/no test across all runs. That is chance level for these small human actions in whole frames. With 10 clips per run, each clip is 10 points and the 95% interval around 4/10 is roughly 15–75%, so no difference measured here is significant. Several negatives got confident "yes" answers, so the model doesn't simply lean towards "no". Two of them could be events VIRAT didn't annotate and are worth checking by eye (`later.md`).

What `inspect_clip` did get right: coarse, vehicle- and scene-level facts (car 3 parking with explanation-first output, "no bus", "a white pickup in frame 6").

