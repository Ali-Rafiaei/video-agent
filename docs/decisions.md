# Decisions

One entry per decision: what was chosen and why. Newest at the bottom.

## Day 11 (2026-12-02)

**D1. Camera: VIRAT scene 0002.**
Release 2.0 has 329 clips from 11 scenes. Event counts are per scene, combining the full recordings (short names, scenes 0000 and 0001 only) and the cut clips (long names, `VIRAT_S_XXYYZZ_KK_SSSSSS_TTTTTT`).
- Scene 0002 has 107 events in 31 clips and covers 7 of the 12 event types. Most are person-vehicle interactions: get out 40, carry 24, get in 21, open trunk 9, close trunk 9, unload 3, load 1.
- 0002 also has the most footage of any scene (86 min), parked cars for zone and dwell events, and the best coverage in the DIVA re-annotation (47 entries, 37 activity types). DIVA is useful for cross-checking gold labels later.
- Rejected 0102 (425 events) and 0100 (365 events): 79% and 47% of their events are "carrying". With entering and exiting a facility, that is almost everything they contain. An eval set from them would be dominated by one or two question types, and vehicle questions couldn't be asked.
- Rejected 0400 (90 events, 78 min): similar variety to 0002, but fewer events and fewer clips with events.

**D2. Footage: all 31 scene-0002 clips that have events (about 76 min), not 10 videos.**
The plan assumed long videos. Scene 0002 is split into clips of about 2 minutes each, so 10 clips would be only about 20 minutes and too few events for an 80-question eval set. The 8 clips without events are left out for now. Indexing 76 min at 5 fps is well within the 3090's budget.

**D3. Ground truth: release 2.0 `.txt` annotations, not DIVA KPF.**
The `.txt` format is simple to parse, and the 12 event types map directly onto question templates. Use DIVA only on Day 31, to cross-check questions whose gold answer looks wrong.

**D4. Timestamps: frame numbers in annotations count from the start of the clip.**
Checked on `VIRAT_S_000200_00_000100_000171`: its events sit on frames 637–832, but frame numbers counted from the start of the full recording would begin around frame 3,000. So `t = frame / fps` within each clip. The seconds in a long file name are offsets into the original recording, used only to order clips.

**D5. The annotation loader skips entries that are empty folders.**
In the extracted release, 54 `events.txt` files, 54 `mapping.txt` files and 14 `objects.txt` files are empty folders, not files. Treat them as clips with no annotations.

**D6. Nothing public (repo, README, demo) contains VIRAT footage.**
The VIRAT usage agreement forbids distributing any part of the dataset to people who haven't agreed to its terms. The only exception is a few frames or short clips in scientific publications or lectures, and a public Hugging Face Space or a portfolio README is neither. Development and evals use VIRAT locally. The public demo (Day 37), and any GIFs or screen captures shown publicly (Days 28 and 38), use footage I record myself.

## Day 12 (2026-12-02)

**D7. Release 2.0 annotation format** (from `data/raw/release2/docs/README_format_release2.txt`, checked against the 31 scene-0002 clips).

`events.txt`: one line per event per frame, space-separated, CRLF line endings.
1 event_id (unique within a clip only) · 2 event_type · 3 duration (frames) · 4 start_frame · 5 end_frame · 6 current_frame · 7 x (left) · 8 y (top) · 9 w · 10 h

Event types: 1 loading an object into a vehicle · 2 unloading from a vehicle · 3 opening a trunk · 4 closing a trunk · 5 getting into a vehicle · 6 getting out of a vehicle · 7 gesturing · 8 digging · 9 carrying an object · 10 running · 11 entering a facility · 12 exiting a facility

`objects.txt`: one line per object per frame.
1 object_id (unique within a file) · 2 duration · 3 current_frame · 4 x · 5 y · 6 w · 7 h · 8 object_type
Object types: 1 person · 2 car · 3 other vehicle · 4 object (usually carried) · 5 bike

`mapping.txt`: one line per event: event_id, event_type, duration, start_frame, end_frame, n_objects, then one 0/1 column per object (object_id = column number − 7, counting columns from 1).

Checked in the data, not stated in the README:
- Frames are 0-based (smallest start frame is 0), and `end_frame` is inclusive: `duration == end_frame − start_frame + 1` for all 107 events. So an event spans `[start/fps, (end+1)/fps)`.
- event_type, duration, start and end are constant across an event's lines. Read them from the first line; don't use min/max of current_frame (event 44 in `000200_04` has 73 frames without a box).
- Event IDs aren't renumbered per clip (some clips start at 31 or 36), so the key is `(clip_id, event_id)`.
- Scene-0002 events last 0.6–58.9 s (median 4.9 s at 30 fps).
- `objects.txt` has an undocumented object_type 0 (21,840 rows), and two files have a few corrupted lines with merged columns (`000200_01`, `000206_09`). This doesn't affect `load_events`, which reads only `events.txt`. Anything that reads `objects.txt` must skip lines that don't have 8 columns.

**D8. `extract_clip` returns up to `n_frames` unique frames, not exactly `n_frames`.**
When the time range holds fewer frames than `n_frames` (under about 0.5 s for 16 frames), it returns each frame once instead of repeating frames. Repeats cost about 144 VLM tokens each, add no information, and could make the VLM think nothing moved. The card's test changes from "exactly `n_frames`" to "at most `n_frames`, unique, inside the range".

**D9. The project environment lives at `~/.venvs/video-agent`, not `.venv/` in the repo.**
The repo is on an NTFS drive mounted through FUSE, which has no execute bit, so `uv run pytest` (and every other console script) failed with "Permission denied". Setting `UV_PROJECT_ENVIRONMENT=~/.venvs/video-agent` (a fish universal variable) puts the environment on the ext4 home drive. That also lets uv hardlink from its cache. The repo, `pyproject.toml` and `uv.lock` are unchanged.

**D10. `inspect_video.py` draws the annotated event box and saves an enlarged crop.**
Scene 0002 is filmed from far away, so people are about 30-60 px tall and the Day 12 "debug frames show the event" check was unreliable on bare frames. The script reads the per-frame event boxes itself (`load_events`/`GtEvent` stay times-only, as the card specifies) and saves `*_full.jpg` (box + label) and `*_crop.jpg` (padded crop, enlarged to 448 px). Debug output only; ground truth never reaches the index.

## Day 13 (2026-12-05)

**D11. YOLO runs at `imgsz=1280`, not the default 640.**
Frames are 1280×720 and scene 0002 is far-field: people are about 20 px tall. At 640 the frame is halved before detection, so people would be about 10 px, below what YOLO detects reliably. 1280 keeps native resolution and still runs at about 14 video seconds per wall second (see `benchmarks.md`).

**D12. The tracker stays at 5 fps. Person tracks fragmenting is a known limitation.**
On `VIRAT_S_000200_00_000100_000171`, which has 2 real people, 5 fps gave 8 person tracks and 10 fps gave 12, at 1.7× the cost (12.5 vs 7.5 video s per wall s). Parked cars keep one ID for the whole clip at both rates. The cause is the detector, not motion between frames: people are about 19 px tall with confidence about 0.25–0.35, so they drop below threshold on some frames. More frames give more chances to drop out, and ByteTrack's `track_buffer` (30 frames) shrinks from 6 s to 3 s. Also, ultralytics re-matches lost tracks only in the first stage, where `fuse_score` requires IoU × confidence > 0.2, which a small, low-confidence box rarely reaches. Consequence: person counts overcount, and a person's visit can split into several tracks. Candidate fixes are in `later.md`, to be measured on Day 34 against this 8-tracks-for-2-people baseline.

**D13. `model.track(..., persist=False)`, not `persist=True` as on the card.**
With `persist=True`, ultralytics reuses the same tracker for every video in one run: IDs don't restart, and a lost track from one clip can be matched to a box in the next clip. Clips are separate recordings, so each video gets a fresh tracker. Track IDs are made unique across videos by the `f"{video_id}:{local_id}"` prefix.

**D14. `lap` is a declared dependency (`uv add "lap>=0.5.12"`).**
ByteTrack's matching needs it. When it is missing, ultralytics runs `pip install lap` by itself at runtime, which would put a package in the environment that `uv.lock` doesn't know about.

**D15. One SQLite transaction per video.**
The insert helpers in `store/sqlite.py` don't commit. `index_video` wraps the video row, tracks, detections and `indexed_stage = 1` in one `with conn:` block. A crash halfway leaves nothing, rather than a video with tracks but only some of its detections. That makes "skip videos at stage ≥ 1" a safe rerun rule.

**D16. `agnostic_nms=True`: duplicate boxes are removed across classes, not per class.**
By default YOLO's non-maximum suppression runs separately for each class, so a van scored as both car and truck keeps both boxes, and ByteTrack tracks them as two vehicles. In `VIRAT_S_000200_03_000657_000899` at 64 s, car track 35 and truck track 39 had almost the same box (IoU ≈ 0.83). With agnostic NMS that clip went from 23 car + 10 truck tracks to 21 + 8, and the van is one track. Person tracks stayed the same (8 and 21).
Why it doesn't remove people next to cars: NMS only merges boxes with IoU > 0.7. IoU doesn't depend on distance (it's a ratio of areas), and a person's box is about a third of even a car's rear view, so a person and a car top out around IoU 0.3, even at the trunk.
Known cost: a rider and their bicycle or motorcycle have similar boxes and can exceed 0.7, so one of them may be removed. That was accepted without testing: scene 0002 has only 8 annotated bikes, in 2 of 31 clips (`VIRAT_S_000201_00_000018_000380` and `VIRAT_S_000206_09_001714_001851`), and no VIRAT event type involves a bike. If it matters later, test on `000201_00`, which also has trunk events at 305–325 s.

**D17. Zone enter/exit: only changes we actually saw, held for 1 s, timestamped when they started.**
The test point is the box's bottom-centre, where the object touches the ground (zones are drawn on the ground). A change only counts once it has held for 1 s, which stops a box wobbling on a zone edge from producing dozens of enter/exit pairs. The 1 s is measured in time (`t_s`), not as 5 samples, because tracks have gaps where the detector missed the object. The event's timestamp is when the change started, not when it was confirmed. A track that starts or ends inside a zone gives no enter or exit, because we never saw it cross the line (a car parked when the clip starts didn't arrive at 0 s). A point exactly on an edge counts as inside. This rule also keeps broken person tracks (D12) from inventing events: when person 12 becomes person 15 in the middle of a zone, track 12 ends inside it and track 15 starts inside it, so neither gives an exit or an enter.
Known limits: a crossing shorter than 1 s gives no event (car 153 in `VIRAT_S_000200_03_000657_000899` crosses `sidewalk_b` with none). And entering a zone is not the same as stopping in it: at 232 s the same car drives along the edge of `parking_row_d` for 6 s and gets an enter and an exit without parking. "Parked in row d" questions need zone + stationary, not enter alone.

**D18. Stationary: box centre within 2% of frame width (≈ 26 px) for at least 10 s, labelled with the smallest zone it stood in.**
For each sample, the 10 s window starting there is still if every box centre in it is within 26 px of the first one. Overlapping still windows join into one event, so a car parked for 60 s gives one event, not fifty. The box centre is used, not the bottom-centre, because a standing person's feet move but their box centre barely does. The zone is the smallest one that contains the ground point at the middle of the interval: a car in row d is also inside `parking_lot`, and row d is the more specific answer. This lets "parked in row d for over a minute" be a single SQL query. Known limit: a fragmented track splits its stationary time (D12), and each piece needs 10 s on its own.

**D19. `build_index` runs stage by stage (all videos through tracking, then all through events, then all through embeddings), not video by video.**
- Only one model is on the GPU at a time. YOLO is freed before SigLIP 2 loads, and later the vLLM server (Day 17) needs most of the card.
- A crash in a later stage never costs earlier work. Each stage commits per video and records it in `videos.indexed_stage`, so a rerun continues where it stopped.
- Each stage only runs for videos below it, and a model only loads if some video needs its stage, so a second run of a finished index does nothing and loads nothing (about 1 s).
- Each stage can be timed on its own, which `docs/benchmarks.md` needs.
Cost: no video is fully searchable until the last stage reaches it. That doesn't matter for an offline batch job.
Stage 3 writes to Chroma and then sets the stage in SQLite. The two stores can't share a transaction, so a crash between them leaves the video at stage 2, and the rerun's `upsert` overwrites the same frame ids without duplicating anything.

**D20. Search thumbnails go to `data/debug/search/` (gitignored), not `docs/img/` as the roadmap says.**
They are VIRAT frames, and D6 keeps VIRAT footage out of the public repo. Only a results table (query, video, time, score, verdict) is committed, in `docs/benchmarks.md`.

**D21. Stage 2 also writes a `track_zones` table (track, zone, start_s, end_s), so `query_tracks(zone=...)` is a plain SQL read.**
The alternatives were to infer zones from events, or to run point-in-polygon on every query. Events miss any track that is already inside a zone when first seen and never stops there for 10 s: 1,426 of the 3,111 visits have no event. Point-in-polygon at query time means up to ~590k detections per call, too slow for a 200 ms tool budget.
Visits use the same 1 s hysteresis as enter/exit, so the two agree: every enter starts a visit and every exit ends one (checked on the full index).

**D22. `search_frames` removes near-duplicate hits with temporal NMS (5 s window), not MMR.**
Neighbouring frames of the fixed camera are about 0.998 similar, so MMR's embedding-diversity term can barely tell them apart. Skipping any hit within 5 s of a better hit in the same video targets exactly the redundancy we see. The tool fetches 5× top_k from Chroma, so top_k hits survive the removal.

**D23. A stationary event matches a zone if the object stood anywhere inside it, not only in the zone its `zone` column names.**
The column holds the smallest zone (D18), so a car parked in `parking_row_d` is labelled `parking_row_d`. Matching the column alone, "stationary in parking_lot" found 14 events; also checking the track's zone visits (D21) finds 819.

**D24. The local VLM is Qwen3-VL-8B-Instruct-FP8, not the roadmap's Qwen2.5-VL-7B-Instruct-AWQ.**
Qwen2.5-VL is from early 2025. Qwen3-VL (October 2025) is the same family and chat format, and its technical report puts the 8B on par with Qwen2.5-VL-72B on video tasks. Qwen publishes the FP8 checkpoint itself and recommends vLLM. The cost is memory: about 9–10 GB of 8-bit weights instead of about 6 GB at 4 bits. The RTX 3090 also has no FP8 hardware, so vLLM stores the weights in 8 bits but computes in 16 bits, which saves memory but no time. The fallback, if it won't load or is too slow, is Qwen2.5-VL-7B-AWQ. Swapping is a model name in the serve command and the config, since the agent only talks to vLLM's OpenAI-compatible API.

**D25. The VLM's JSON verdict lists `explanation` before `answer`.**
With constrained decoding the model writes the fields in schema order, so `answer` first meant committing to yes/no before any reasoning. On car 3 parking (`000200_00`, 5–25 s, 8 frames), answer-first said "no" at 0.98 confidence, though the same model described the parking correctly when asked to describe the clip in free form. Explanation-first said "yes" at 0.95, and the "is there a bus" control stayed "no". That's one clip, so the 10-clip test is the real check.

**D26. `inspect_clip` keeps 448 px frames, and its yes/no on small human actions is not treated as evidence.**
Full-resolution frames scored the same as 448 px on identical clips (6 vs 6 and 5 vs 5) at 3× the latency (4.1 s vs 1.4 s). Across all 10-clip runs the model is at about 40% on getting in or out of a vehicle, opening a trunk and carrying, which is chance. The agent should use `inspect_clip` for vehicle- and scene-level checks, and lean on tracks and events for human actions. The eval keeps 3 s padding for getting in or out, because the approach to the car is the visible part, but it has no measured effect.

