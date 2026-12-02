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
