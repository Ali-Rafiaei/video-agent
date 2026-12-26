# Later

Ideas outside the current plan. Not to be built before Day 40.

## Tracking

- **Fewer person-track fragments (Day 34 candidate fix).** Baseline: 8 person tracks for 2 real people on `VIRAT_S_000200_00_000100_000171` at 5 fps (D12). Options, cheapest first:
  - a custom ByteTrack config with `fuse_score: False`, so lost tracks are re-matched on IoU alone
  - a longer `track_buffer`
  - stitching tracks afterwards: join a track that ends to one of the same class that starts nearby within a few seconds
  - tiled inference (e.g. SAHI) to raise detector confidence on small people
- **Store `videos.path` relative to the repo root.** It is absolute now, so `index.db` only works on this machine.
- **Static objects detected as people.** Two fixed objects in scene 0002 become person tracks that never move, so they produce long `stationary` events:
  - the pay station in `parking_row_d`, around box (1059,370)-(1069,401): person track 12 in `VIRAT_S_000200_03_000657_000899`, conf ≈ 0.5, stationary for 197 s
  - the no-entry sign at the back, around (964,273)-(973,300): person track 29 in `VIRAT_S_000200_00_000100_000171`, conf ≈ 0.3
  A confidence threshold won't remove the pay station without also losing real far-away people. Candidate fix: list these boxes per camera in the zones YAML and drop person detections with IoU > 0.7 against one. A real person standing next to the pay station (track 5 in the same clip) only partly overlaps it, so they should survive.

## Search

- **Small actions are invisible at 224 px.** Trunk and box queries returned 0 of 3. Possible fixes: tiles or crops around person tracks before embedding, or the 384/512 px SigLIP 2 variants. Measure against the 5-query table in `benchmarks.md`.

## VLM

- **Crop around a track for `inspect_clip`.** Annotated people are about 25×15 px in 448 px frames, and full-resolution frames didn't help (D26). Candidate: an optional `track_id` argument. The tool reads the track's boxes for the window, crops a region a few times the box size around them, and sends the crops, so the person fills the frame. That's the index telling the VLM where to look. Baseline: about 40% on the 10-clip eval in `benchmarks.md`.
- **A larger eval for `inspect_clip`.** 10 clips can't detect differences under about 30 points. 40 or more clips across seeds would be needed to compare prompts, crops or models.
- **Possible unannotated events.** The model said "yes" on these event-free windows repeatedly. Check by eye before treating them as hallucinations:
  - `VIRAT_S_000201_08_001652_001838` 43–58 s: "carrying" and "getting into a vehicle", both seeds
  - `VIRAT_S_000200_00_000100_000171` 36–66 s: "carrying", 3 of 3 runs, while the two workers are there
- **Rewording "carrying an object".** VIRAT counts backpacks; the model looked for things held in hands. Matching the wording to the dataset would raise the score without making the agent better at real questions, so it's only worth doing together with a real-question eval.

