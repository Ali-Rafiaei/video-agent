# Data

Nothing in `data/` is committed except this file.

## Source

VIRAT Video Dataset, Ground Release 2.0, hosted by Kitware: https://viratdata.org/

- **Annotations and docs:** `annotations-and-docs.zip` from the release's `zipfiles` folder on https://data.kitware.com (VIRAT collection > Public Dataset > VIRAT Video Dataset Release 2.0 > VIRAT Ground Dataset). Extracted to `raw/release2/`.
- **Videos:** downloaded one clip at a time from the `videos_original` folder of the same release with `scripts/download_virat.py`. Each file is checked against the release's `viratdata.sums.txt`.
- **DIVA re-annotation (cross-check only):** https://gitlab.kitware.com/viratdata/viratannotations, cloned to `raw/annotations/`.

## Terms of use

VIRAT Video Dataset Usage Agreement: https://viratdata.org/resources/VIRAT-Video-Data-Set-Protection-Agreement-1-4-11.pdf

- Research and commercial use are allowed.
- Do not seek out or disclose personally identifiable information.
- No distribution to third parties who haven't agreed to the terms. The only exception is a few frames or short clips in scientific publications or lectures.

Because of the last point, this repo never contains VIRAT video, and the public demo does not use VIRAT footage (see `docs/decisions.md`, D6).

## What is used

- **Camera:** scene 0002 (reasons in `docs/decisions.md`, D1).
- **Clips:** the 31 scene 0002 clips with a non-empty events file, about 76 min and 4.5 GB, from recordings `000200`–`000203` and `000205`–`000207`. The 8 clips without events are not used.
- **Ground truth:** release 2.0 `*.viratdata.{events,objects,mapping}.txt`. Only the eval generator and the checks on Days 12 and 17 read these; they are never indexed (D3).

## Layout

```
data/
├── raw/
│   ├── release2/
│   │   ├── annotations/        # *.viratdata.*.txt (some entries are empty folders, see D5)
│   │   ├── docs/               # format README, intro PDF, file list
│   │   ├── homographies/
│   │   ├── videos_original/    # the 31 scene 0002 clips (.mp4)
│   │   └── viratdata.sums.txt  # MD5 checksums
│   └── annotations/            # DIVA KPF annotations (git clone)
└── index/                      # built by vagent.ingest.build_index
```

## Reproduce

```
uv run python scripts/download_virat.py
```
