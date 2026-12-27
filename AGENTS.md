# AGENTS.md — working guide for PedX-Insight

Guidance for AI agents (and humans) working in this repository. Read this before making changes.

## What this project is

PedX-Insight is a computer-vision **toolkit for analyzing global pedestrian crossing behavior**
from street/dashcam videos. It runs YOLO-based detectors and CSV-driven logic over a video and
writes per-video results, then aggregates them across a dataset of cities for statistical study.

## How it runs

- **`main.py`** — single entry point. `--mode <name>` dispatches to one analysis module.
  ```bash
  python main.py --mode <mode> --source_video_path PATH [--analysis_interval 1.0] [--weights_yolo yolo11n.pt]
  ```
  `--mode single_all` runs the whole per-video pipeline; `--mode mul_all` does so for every video
  in a folder. See `README.md` for the full mode list.
- **`run.py`** — batch driver over a mapping CSV: per row it downloads (yt-dlp), analyzes
  (`main.py --mode single_all`), then deletes the video. `--start_row`, `--start_step`.
- **Aggregation** (run after per-video analysis):
  `python get_all_pede_info.py` and `python get_all_video_info.py` → `summary_data/*.csv`;
  `python statistics_with_pdf_save.py` → stats CSVs + PDFs.

## Repository layout

```
main.py                     mode dispatch
run.py                      batch download→analyze→delete
new_track_id_with_imgs.py   pedestrian tracking (produces [B1]tracked_pedestrians.csv) — upstream of most modules
dataset*.py, update_dataset.py   dataset/mapping helpers
get_all_*.py, statistics_with_pdf_save.py   cross-video aggregation + stats
modules/<name>/<name>.py    one analysis module each; exposes a run_*/detect_*/… function
modules/localization/localize.py   video→lat/lon via the `monocular_osm` pip pkg, see "Localization"
modules/scene_seg/scene_seg.py     [E10] Mask2Former/Vistas segmentation (`--mode scene_seg`; also a by-product of crosswalk)
modules/crosswalk/crosswalk_seg.py [E7] crosswalk from segmentation (replaced the invalid YOLO crosswalk.py)
modules/paths.py            RESULTS_ROOT (env PEDX_RESULTS_ROOT, default analysis_results)
modules/pipeline.py         stage graph, concurrent execution, manifests, resume
modules/detection.py        inference settings every Ultralytics call must pass
modules/frames.py           sampled and indexed frame access (use instead of read loops or seeks)
modules/ground_plane.py     positions on the road in metres (use instead of px / scale)
modules/light_state.py      observed traffic-light state (unseen is unknown, never the last colour)
modules/provenance.py       [A0] per-mode provenance (git sha, weights digest, packages)
modules/completeness.py     shared "is this folder fully analysed" gate for both aggregators
modules/mapping_utils.py    shared city join to mapping.csv (normalised names, 0-as-missing)
modules/stats_utils.py      cluster-robust CIs, BH-FDR, city-level collapse, age bands
statistics_inferential.py   variance partition + adjusted associations (statsmodels)
validation/                 JAAD ground-truth benchmark of the detectors (see validation/README.md)
tests/                      pytest suite (plain asserts; also runnable as scripts)
analysis_results/<video_name>/   per-video outputs (NOT tracked)
summary_data/               aggregated outputs (TRACKED: the published dataset's history)
```

## Pipeline data-flow conventions

- Each module resolves its own paths as `<RESULTS_ROOT>/<video_name>/[CODE]name.csv`, where
  `<video_name>` is the video filename without extension and `RESULTS_ROOT` comes from
  `modules/paths.py` (env `PEDX_RESULTS_ROOT`, default `analysis_results`). **New modules must
  use `RESULTS_ROOT`, never a literal `"analysis_results"`** -- benchmark runs rely on the
  redirect to stay out of the published dataset. It is bound at import time: tests must patch
  the module constant, not set the env var mid-process. Output codes: `[A0]` provenance,
  `[B1]` tracking, `[P*]` pedestrian attrs, `[V*]` vehicle, `[E*]` environment (`[E10]` scene
  segmentation), `[C*]` crossing/advanced, `[A1]`/`[A2]` video/pedestrian summaries,
  `[L1]` localization.
- Modules read the CSVs of upstream modules (e.g. crossing/risky/summary all consume
  `[B1]tracked_pedestrians.csv` and `[C3]crossing_judge.csv`). **When you change a producer's
  columns, grep for every consumer.** Producer/consumer column mismatches are the most common bug
  class here (e.g. `'Total'` vs `'total'`, `id` vs `track_id`).
- **`frame_id` base differs across modules.** Tracking is 1-indexed (`frame_id` starts at 1);
  several detectors are 0-indexed. They still align at the sampling stride `N = ceil(fps*interval)`
  because lookups happen at multiples of `N`. Be careful when adding cross-module frame lookups.
- **Producer density differs.** Some detectors write one row per *analyzed* frame (traffic light,
  traffic sign, accident, sidewalk, vehicle type); others write one row per *frame* with
  carry-forward (crosswalk, weather, daytime, road condition). Summary code (`modules/summary/
  video_info.py`) divides each metric by that source's own `len(df)`, **not** total video frames —
  keep that when adding metrics.
- **Sidewalk is special:** `modules/sidewalk/sidewalk_detect.py` runs as its own **subprocess**
  (`python modules/sidewalk/sidewalk_detect.py …`) because of SGDepth's relative imports; it needs
  external weights (see README link).

## Pipeline execution

`modules/pipeline.py` runs up to `--workers` stages at the same time (`PEDX_PIPELINE_WORKERS`,
default up to 4). Rules that follow from this:

- Declare every file a stage reads through its prerequisites in `STAGES`. An undeclared input is a
  race; `test_every_stage_declares_the_files_it_reads` checks it.
- Add a mode that decodes the video to `VIDEO_MODES`.
- Serialise read-modify-write on a file that several stages share with `file_lock`, and write JSON
  with `atomic_json`. Windows refuses to replace a file that another process holds open.
- The parent process writes `[A0]provenance.csv` and the manifest. Stages do not.

## Dependency policy

`pyproject.toml` declares the dependencies, `uv.lock` pins them by hash. Target the newest releases.

- Upgrade with `uv lock --upgrade`, then run the tests on Python 3.12 and 3.15.
- `tests/test_weights.py` loads every checkpoint. CI has no weights and skips it, so run it locally
  after each upgrade. PyTorch 2.16 stopped reading the SGDepth format by default.
- Ultralytics changes prediction defaults between releases without a major version. Every inference
  call passes `NMS` from `modules/detection.py`. After upgrading `torch`, `ultralytics`,
  `transformers` or `opencv-python`, compare detector outputs on the same video with the old
  environment before merging.
- OpenCV 5.1 applies the colour matrix and transfer curve that a video declares. OpenCV 5.0 decoded
  every BT.709 video (most of YouTube) with the BT.601 matrix, a mean error of 8 grey levels. Results
  from the two versions are therefore not pixel-comparable. JAAD clips carry no colour tags and
  decode identically. Downloads request SDR, because HDR shifts brightness by about 20 levels.
- Only `opencv-python` may provide `cv2`. Never add `paddlex`: it caps `numpy<2.4`.
- Recreate a damaged environment instead of repairing it. `scripts/check_environment.py --imports
  --strict` reports drift.

## Localization (`--mode localize`)

Wraps the [Monocular-OSM-Localization](https://github.com/M-Colley/Monocular-OSM-Localization)
tool (video + city → lat/lon on OpenStreetMap), now a pip package (distribution
`monocular-osm-localization`, import name `monocular_osm`). Code: `modules/localization/localize.py`.

- The tool is an **optional** dependency with its own environment (heavy osmnx/open3d/pycolmap
  stack); see `docs/ENVIRONMENT.md`. It is
  **never imported** — always run as a **subprocess** via `python -m monocular_osm.cli` (≡ the
  `osm-localize` console script) so its heavy stack stays out of PedX's process. The interpreter
  is resolved: `--osm_python` → `$OSM_LOCALIZATION_PYTHON` → PedX's own interpreter when
  `monocular_osm` is importable there (probed via `importlib.util.find_spec`). So installing the
  package into PedX's venv makes localize run with no separate interpreter. The subprocess runs
  in a gitignored `osm_localization_cache/` (its `--data-dir`) so its caches never litter the repo.
- **`MLY_TOKEN` must be set for usable accuracy.** The tool's default VPR source is `mapillary`;
  without the env var it silently falls back to sparse KartaView and the GPS-free result degrades
  from ~30–156 m to kilometre-scale (which is why the current `all_video_locations.csv` shows
  `confidence_level=low` / 4–14 km spreads). `subprocess.run` passes no `env=`, so the token is
  inherited from the parent process — nothing in PedX needs changing beyond setting it.
- Emits per-video `[L1]localization.csv` (`lat`, `lon`, `confidence_level`,
  `confidence_spread_m`, `street_names`, `status`, `candidates`). `--city` is inferred from
  `mapping.csv` if omitted — the video id is everything after the FIRST underscore of the
  filename stem (YouTube ids can contain underscores; never rsplit).
- `run.py --localize` runs it per video after analysis and BEFORE deletion (Step 2.5,
  `check=False` so failures never block the batch). Not part of `single_all`/`mul_all`.
- `get_all_video_locations.py` aggregates all `[L1]` files →
  `summary_data/all_video_locations.csv` (city/video_name derived from the folder name, NOT
  from the [L1] row — keeps join-consistency with all_video_info.csv). That CSV is the input
  contract of PedX-Visualizer's `scripts/import-video-coordinates.js` (joins `videos.link`,
  writes real latitude/longitude + street_name + localization_confidence, replacing mock data).
- Setup is documented in `README.md` → "Video Geolocation".

## Cross-repo pipeline (Crawler → Insight → Visualizer)

- PedX-Crawler (`../PedX-Crawler`) discovers videos → `data/outputs/discovery.csv`;
  its `scripts/discovery_to_mapping.py` converts that to this repo's `mapping_one_each.csv`
  (+ merges city rows into `mapping.csv`). Names are underscore-free (`London1`) by design.
- This repo analyzes (`run.py`) → `analysis_results/<name>_<videoid>/…` → aggregators →
  `summary_data/all_video_info.csv`, `all_pedestrian_info.csv`, `all_time_info.csv`
  (produced from run.py's `[A3]analysis_time.csv`, keyed by link), `all_video_locations.csv`.
- PedX-Visualizer (`../PedX-Visualizer`) ingests those CSVs (`scripts/aggregate-csv-data.js`,
  UPSERT key = `videos.link` = bare YouTube id) and imports real coordinates
  (`scripts/import-video-coordinates.js`). `all_video_info.csv` also carries
  `data_collected_date` (analysis date) for the Visualizer's temporal features.

## Testing / verification conventions

`python -m pytest -q tests` runs the suite (plain asserts; each file also runs as a script).
`tests/test_aggregation_integrity.py` pins bugs that reached published data (risky-crossing
evidence rule, completeness gate, `'1.0'` flag tokens, city join, NA cluster ids). Also:

1. **Byte-compile** touched files: `python -m compileall -q <files>`.
2. **Exercise CSV-driven logic end-to-end** with synthetic inputs — build a tiny video with
   `cv2.VideoWriter` + synthetic `[B1]`/`[E*]`/`[V*]` CSVs under `analysis_results/<name>/`, then
   call the module functions and assert on the output CSV. (The CV *detector* modules need YOLO
   weights/GPU and can't be run headless; the crossing/summary/localization logic can.)
3. Prefer the dedicated tools (Read/Grep/Edit) over shell text utilities.
4. Do temp work under the scratchpad dir, never in the project tree; clean up `__pycache__`.

## Gotchas / known rough edges

- `analysis_results/` is runtime-only and untracked. `summary_data/` IS tracked: its history is
  the history of the published numbers. Aggregators `mkdir` both; keep that if you add outputs.
- **A scheduled task ("PedX Nightly Publish", 03:00, `scripts/nightly_publish.ps1`) builds a
  fresh checksummed release from immutable configured revisions of both repositories.**
  `PEDX_PUBLISH_REF` / `PEDX_VISUALIZER_PUBLISH_REF` default to `refs/heads/main`; arbitrary
  working-tree edits are not published. Missing completed manifests or incompatible releases
  fail closed and retain the previous active dataset. The Visualizer importer keys on the exact column names of the `summary_data`
  CSVs; adding columns is safe, renaming is not (coordinate with whoever owns PedX-Visualizer).
- **Statistics rules** (see the docstrings of `statistics_with_pdf_save.py` and
  `modules/stats_utils.py`): rows are clustered in cities, so publish n, number of cities and
  a cluster-robust CI with t(cities - 1) quantiles with every rate, and blank under-powered
  cells; NA is not 0 (never listwise-delete on one metric to compute another); weight cities
  equally across cities; never mix measured values with the imported city constants (`crossing_time`/`crossing_speed`
  come from an external study); correlate city-level covariates on one row per city and
  country-level covariates on one row per country; adjust p-values only within the pairs that
  contain a PedX metric.
- pandas 3: `str + NA` is NA (fillna before building ids), `.values` can be read-only under
  copy-on-write, and an int column gains NA -> float -> `'1.0'` in CSVs (use `Int64`).
- **The crosswalk detector was invalid and has been replaced (2026-10-16).** The old YOLO
  `modules/crosswalk/crosswalk.py` kept `cls_id == 0`, which its `best.pt` names
  `Flexible_delineator_post` (class 4 is `crosswalk`) -- unchanged since the first commit. Against
  JAAD's per-frame `ped_crossing` (all 346 clips) it was at chance (ROC-AUC 0.50, never fired) and
  class 4 is at chance too, so it could not be patched. `main.py --mode crosswalk` now runs
  `modules/crosswalk/crosswalk_seg.py` (Mask2Former / Mapillary Vistas; JAAD F1 0.91, ROC-AUC
  0.95) with the SAME `[E7]` schema, and also writes `[E10]scene_segmentation.csv`. It needs the
  `transformers` weights (`$PEDX_HF_CACHE`, else `E:/PedX-validation-data/hf_cache`, else the
  default HF cache, downloading ~0.9 GB on first use). **Folders analysed before the switch still
  carry the invalid values** (`crosswalk_prob`, `crosswalk_usage_ratio`, per-pedestrian
  `crosswalk`/`crosswalk_use_or_not`, `crosswalk_coeff.csv`, `[S2]` and `[V8]` crosswalk boxes)
  until their videos are re-analysed; `code_version` in `all_video_info.csv` says which revision
  made each folder. Box GEOMETRY from the new module is not validated (JAAD has no boxes), and `[S2]`
  stripe calibration found no samples on the real clip tried. `validation/results/JAAD_REPORT.md`
  has the per-module verdicts; run `validation/` before trusting any detector.
- **Other validity limits from the same benchmark** (see its Findings section): the weather
  classifier is at chance (kappa -0.06; "rain" is overpredicted 29% vs 8%), inferred gender and
  age are at the majority-class baseline, `[C3]` finds only ~56% of crossing pedestrians (counts
  are lower bounds; ~40% of pedestrians are split over >= 2 track ids), and JAAD's `traffic_light`
  label is not a visibility label.
- **Unknown is a value of its own.** Detectors leave a cell blank where they had no sample, and
  consumers must not read that as "absent" or "no": `[C5]ran_red_light` is True, False or blank
  (`n_light_readings`, `light_coverage` give the evidence), `[P12]` looking needs `n_pre_frames`,
  blank `[E6]`/`[E1]` rows were never decoded, and `avg_road_width` or `avg_vehicle_total` of -1
  means not observed.
- **Road width in metres is always blank.** The image method recovers neither a synthetic 7 m nor a
  5 m road. `[E5]` keeps the width in warped-image pixels, which is not comparable between videos.
- **Never divide an image displacement by px/m to get metres.** That is valid for sideways motion
  only. Use `modules/ground_plane.py`, and test new kinematic code with the pinhole camera in
  `tests/test_ground_plane.py`. Before this module existed, a vehicle that drove along the street
  read about a fifth of its speed, and a pedestrian walking toward the camera counted as waiting.
  `[S1]`, `[V8]`, `[P3]`, `[P11]`, `[I1]`, `[I2]` and `[I3]` files written earlier have to be recomputed;
  these modules read CSVs only, so the videos are not needed.
- **`[P3]` waiting time and `[C5]` red-light running have no ground truth.** They stay
  `experimental` in the metric policy and out of published tables until someone labels them.
- **`[E7]` files without a run manifest are `invalid_legacy`**, even those that the segmentation
  model wrote between 2026-10-16 and 2026-10-28, because nothing records which model made them.
- **City attribution is unverified.** The crawler files a video under the city it searched
  for; titles show some do not depict that city (e.g. Paris2 "How does a blind girl cross the
  road in the UK?", NewYork3 a campaign video). Localization (`--mode localize`) or a manual
  eligibility check is needed before city-level claims.
- **`mapping.csv` comes from [crowd-dataset/crowd](https://github.com/crowd-dataset/crowd)** (CC BY 4.0).
  `gmp` is the metropolitan product in US$ bn. A third of its values were national GDP until
  2026-12-27. `docs/mapping_corrections_2026-12.csv` logs every corrected cell with its evidence.
  `docs/mapping_open_questions_2026-12.csv` lists videos whose seconds two places still claim.
  `tests/test_mapping_integrity.py` rejects new conflicts. Remove a video from the list when you
  resolve it. The source dataset has errors too, so check the video title before copying a value.
- `summary_data/all_time_info.csv` (used by `statistics_with_pdf_save.py` section 1 and the
  Visualizer's `analysis_seconds`) is produced by `get_all_video_info.py` from the per-video
  `[A3]analysis_time.csv` files that `run.py` writes — videos analyzed via bare `main.py`
  (not `run.py`) have no `[A3]` and are simply absent from it.
- CSV encoding is UTF-8 across the aggregation/stats path (city/country names are non-ASCII); keep
  reads and writes consistent.
- On Windows, avoid non-ASCII glyphs in `print()` (legacy code-page `UnicodeEncodeError`).
- Keep module output CSVs header-safe on empty input (write with explicit `columns=…`) so downstream
  `pd.read_csv` never hits `EmptyDataError`.
