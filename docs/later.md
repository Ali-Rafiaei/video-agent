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

- **Spread out near-duplicate search hits (Day 16 candidate).** At 1 fps, one moment fills several top-k slots ("a white van": 95, 96, 97 s of the same truck). Options:
  - **Temporal non-max suppression (recommended):** go down the ranked list and skip any hit within ±N s of an already-kept hit from the same video. It's the same idea as box NMS, applied in time. It's simple, and it's exactly the redundancy we have.
  - **MMR (maximal marginal relevance):** trade relevance against similarity to the hits already picked. It worked in an earlier RAG project, but here every frame of this fixed camera is about 0.998 similar to every other, so the diversity term barely tells frames apart. It would need a strong weighting, or a time-based similarity instead of embedding similarity, which is temporal NMS again.
- **Small actions are invisible at 224 px.** Trunk and box queries returned 0 of 3. Possible fixes: tiles or crops around person tracks before embedding, or the 384/512 px SigLIP 2 variants. Measure against the 5-query table in `benchmarks.md`.
