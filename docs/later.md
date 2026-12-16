# Later

Ideas outside the current plan. Not to be built before Day 40.

## Tracking

- **Fewer person-track fragments (Day 34 candidate fix).** Baseline: 8 person tracks for 2 real people on `VIRAT_S_000200_00_000100_000171` at 5 fps (D12). Options, cheapest first:
  - a custom ByteTrack config with `fuse_score: False`, so lost tracks are re-matched on IoU alone
  - a longer `track_buffer`
  - stitching tracks afterwards: join a track that ends to one of the same class that starts nearby within a few seconds
  - tiled inference (e.g. SAHI) to raise detector confidence on small people
- **Store `videos.path` relative to the repo root.** It is absolute now, so `index.db` only works on this machine.
