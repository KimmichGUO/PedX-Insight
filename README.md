# PedX-Insight: A Toolkit for Automated Analysis of Global Pedestrian Crossing Behavior

## Installation & Environment

Install [uv](https://docs.astral.sh/uv/), then choose one PyTorch build:

```bash
uv sync --locked --extra cu132   # NVIDIA GPU
uv sync --locked --extra cpu     # no GPU
```

`pyproject.toml` declares the dependencies and `uv.lock` pins every package by hash for Linux and
Windows with Python 3.12 to 3.15. Prefix commands with `uv run`, or activate `.venv`.
[`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) covers upgrades, tests and the optional localization
environment. Age and gender estimation (`--mode ag`) downloads its model files on first use.

**Output location.** Every module writes to `analysis_results/<video_name>/`. Set the
environment variable `PEDX_RESULTS_ROOT` to send a run elsewhere (the JAAD benchmark in
[`validation/`](validation/) does this so benchmark clips never reach the aggregators).

**Provenance.** After each successful mode, `main.py` appends a row to
`[A0]provenance.csv` (git commit, dirty flag, a digest of all model-weight hashes, package
versions); `get_all_video_info.py` publishes it as `code_version`.

## Toolkit:
### Reliable runs and dataset releases

Preview dependencies without loading models, or retry only verified unfinished stages:

```bash
python main.py --mode single_all --source_video_path VIDEO --plan
python main.py --mode single_all --source_video_path VIDEO --resume-failed
```

Independent stages run at the same time, up to four on machines with at least 16 CPU threads.
Set `--workers N` or `PEDX_PIPELINE_WORKERS` to change this. Use 1 on a GPU with less than about
12 GB of memory. The number of workers does not change the outputs.

`modules/pipeline.py` owns the dependency graph. Each video has a durable
`[A0]run_manifest.json` with its run ID, configuration, stage outcomes, timing,
output schemas and checksums. Failed prerequisites block consumers. A manual
overwrite invalidates previous completion; previous stage outputs are retained in
the video's `.previous/` directory. The sidewalk stage remains a subprocess.

`run.py` honors the mapping's `start_time`/`end_time`; `--clip-seconds` bounds that
window from its mapped start. Download, analysis and localization are independently
retryable. Requested localization must produce a usable result bound to the analyzed
source-video bytes before source-media deletion. A failed retry preserves the last
successful location and records a separate localization attempt.
`source_mismatch` and `source_unverified` retain the media: analysis and localization
must refer to the same bytes, including after a download has been re-encoded. A low
confidence estimate keeps its uncertainty metadata; confidence alone does not trigger
a retry or establish that the filming city has been verified.

For archive reanalysis, `scripts/reanalyze_archive.py` consumes a private inventory
queue. It processes only `ready_for_reanalysis_location_pending` rows with valid
video IDs and explicit intervals. Start with one bounded acquisition:

```bash
python scripts/reanalyze_archive.py --queue QUEUE.csv --work-root WORK_DIRECTORY --python CV_PYTHON --osm-python OSM_PYTHON --video-id VIDEO_ID --clip-seconds 300 --prepare-only
```

Replace the interpreter placeholders with existing executable paths and keep the
work directory outside the repository. Repeat without `--prepare-only` to analyze
and localize that pilot. Omitting `--video-id` and `--clip-seconds` processes the
ready queue's full mapped intervals. The default GPU mode waits for at least 8 GiB
free VRAM and utilization at or below 25%; `--device cpu` explicitly selects CPU.
The worker never stops another process. Media, logs and atomic state stay under
the work directory; pilot and full-window results are separate. Downloads resume
only when source identity, section bounds and checksums agree. Sources are retained.
Use `--download-python` for a separate yt-dlp environment with its supported
JavaScript components; [the archive guide](docs/ARCHIVE_REANALYSIS.md) documents
isolated installation and acquisition timeouts without changing the CV environment.

The worker leaves location review pending and never publishes automatically.
Structured city reviews in `location_verification_source` bind the reviewer,
evidence, city, source hash and reviewed interval to the completed analysis. A
review of five minutes cannot authorize a later full-video analysis. Recording
dates remain unknown unless independent evidence supplies them. The localization
wrapper preserves the companion's selected answer and tool provenance; a diagnostic
position cannot substitute for an unavailable selected answer.

All aggregators honor `PEDX_RESULTS_ROOT` and `PEDX_SUMMARY_ROOT`. Their raw audit
tables retain legacy measurements with explicit `analysis_status`, `metric_validity`
and `eligible_for_comparison` metadata. A search city is not a verified filming city.
Recording dates remain unknown unless evidence supplies one; `analyzed_at` is a
separate processing timestamp. Known-invalid weather, age/gender and legacy
crosswalk measurements never enter public comparisons. Experimental opt-in does
not make invalid measurements valid or establish geographic eligibility.

Build a release in a **fresh** directory, then validate it without database access:

```bash
python -m scripts.build_release --output PATH/TO/NEW_RELEASE
# In ../PedX-Visualizer:
npm run db:publish -- --csv-dir PATH/TO/NEW_RELEASE --validate-only
```

The release manifest records exact artifact hashes, headers, row counts,
measurement policy, statistics population and analysis run IDs. Preparation fails
when there are no completed runs, when input snapshots disagree, or when a run
changes during aggregation. `--allow-legacy-audit` builds an inspection artifact
that the production publisher rejects. `--skip-stats` explicitly marks omitted
statistics rather than reusing previous files.

`analysis_runs.json` retains source-video hashes, clip configuration, runtime
versions and resolved model references with each release. Local cache paths are
omitted. Coordinates are accepted only when their source-video hash matches the
current analysis; a preserved result from a different clip remains audit evidence.

After review and database migrations, `python publish.py` prepares a fresh release
and invokes the Visualizer's atomic publisher. `python publish.py --dry-run` prints
commands only; `--release-dir` publishes an existing validated artifact. Publication
updates records, coordinates, statistics, views, insights and the active release in
one database transaction. Model intervals remain unavailable until a fit tagged
with that active release succeeds.

The nightly script archives immutable revisions from `PEDX_PUBLISH_REF` and
`PEDX_VISUALIZER_PUBLISH_REF` (both default to `refs/heads/main`), rather than using
the checked-out branch. Commit and review compatible changes in both repositories
before selecting those revisions for publication. Credentials remain in the
Visualizer's local environment file. Releases are retained under
`PEDX_RELEASES_ROOT` (default `%LOCALAPPDATA%/PedX/releases`).

See [the environment guide](docs/ENVIRONMENT.md) for clean installation, observed
constraints, the environment diagnostic and offline CI checks.

| Argument              | Description                                       | Required     | Default        |
| --------------------- |---------------------------------------------------|--------------|----------------|
| `--mode`              | Analysis mode                                     | Yes          | None           |
| `--source_video_path` | Path to the input video/dictionary                | Yes          | None           |
| `--analysis_interval` | Analysis interval in seconds (sampling frequency) | No (Optinal) | `1.0`          |
| `--weights_yolo`      | Path to YOLO weights file                         | No (Optinal) | `"yolo11n.pt"` |

### (1) Analyze multiple videos in a single folder using all the functions in the Toolkit.
```bash
python main.py --mode mul_all --source_video_path PATH/TO/DIR --analysis_interval 1.0 --weights_yolo "yolo11n.pt" 
```
### (2) Analyze one video using all the functions in the Toolkit.
```bash
python main.py --mode single_all --source_video_path PATH/TO/VIDEO --analysis_interval 1.0 --weights_yolo "yolo11n.pt" 
```

### 1. Basic Funtions (Pedestrian Analysis)
#### (1) Detect and Track Pedestrians
```bash
python main.py --mode id_img --source_video_path PATH/TO/VIDEO --analysis_interval 1.0 --weights_yolo "yolo11n.pt" 
```
Result: [B1]tracked_pedestrians.csv (1 Hz, for the appearance/environment modules) **and**
[B2]dense_tracks.csv (dense foot-point trajectory, for the kinematic modules).
The tracker now runs **densely** (default `tracking_fps=15`) so ByteTrack association stays
valid for moving pedestrians, while [B1] is still down-sampled to `analysis_interval`. Set
`tracking_fps<=0` in `ultralytics_pedestrian_tracking_with_imgsave` to fall back to 1-rate tracking.

#### (1b) Pedestrian speed (measured)
```bash
python main.py --mode speed --source_video_path PATH/TO/VIDEO
```
Result: [S1]pedestrian_speed.csv
Measures each pedestrian's walking/net speed in **m/s** from their foot-point trajectory (prefers
[B2], falls back to [B1]). Pixel→metre scale uses a per-pedestrian height prior (bbox height ÷ the
city's `avg_height` from `mapping.csv`, fallback 1.70 m). Per-track columns include `walking_speed_mps`,
`net_speed_mps`, quality fields, and a `reliable` flag. This replaces the previous behaviour where
`crossing_speed` was a city-level constant imported from an external CSV, never measured from the video.
The per-video median flows into `[A1]video_info.csv` as `measured_avg_walking_speed_mps`.
> Note: within-video/relative speed is trustworthy; absolute cross-city m/s is approximate on
> uncalibrated monocular footage — gate on the `reliable` flag.

Speeds, waiting time, PET and groups are measured between positions on the road
([`modules/ground_plane.py`](modules/ground_plane.py)). Sideways motion needs the scale only. Motion toward or
away from the camera also needs the focal length, which is computed from an assumed horizontal field of view.
Set `PEDX_CAMERA_HFOV_DEG` (default 70) when the camera is known; wide dashcams reach 100 degrees and more.
The error of this component is proportional to the error of the focal length: true 60 degrees reads 18 % too
low, true 90 degrees 43 % too high. `depth_frac` in [S1] and [V8] is the share of a track's displacement
along the viewing direction, so `depth_frac < 0.3` selects tracks that hardly depend on the assumption.

#### (1c) Camera ego-motion
```bash
python main.py --mode ego --source_video_path PATH/TO/VIDEO
```
Result: [B3]ego_motion.csv
Estimates the per-frame global background translation (Lucas-Kanade on background features, with the
pedestrian boxes from [B2] masked out) and accumulates it into a camera position. `speed` and `waiting`
subtract it when the camera is actually moving (handheld / dashcam / pan), so pedestrian motion is not
confounded with camera motion. Static-camera videos are left untouched.

#### (1d) Ground-plane scale calibration
```bash
python main.py --mode scale --source_video_path PATH/TO/VIDEO
```
Result: [S2]scale_calibration.csv
Recovers a real ground-plane metric scale from **crosswalk stripe periodicity**: a zebra crossing is a
periodic ground pattern of known real period (default 1.0 m = 0.5 m stripe + 0.5 m gap), so its period in
pixels gives pixels-per-metre at that image depth. Samples across depths are fit to `scale(y) = a*y + b`
(pixels-per-metre vs image row). [S1] prefers this over the height prior when the fit quality is `good`,
and falls back automatically otherwise.
> `stripe_period_m` is a country-dependent assumption — a wrong period scales every speed proportionally.
> The assumed period and a `quality` flag are recorded in [S2] for auditability.

**Scale priority used by [S1]:** stripe ground plane ([S2], ~2-5%) → per-pedestrian height prior
(`avg_height` from mapping.csv, ~10-20%) → lane-width cross-check ([V5]).

#### (2) Phone usage detection
```bash
python main.py --mode phone --source_video_path PATH/TO/VIDEO --analysis_interval 1.0 --weights_yolo "yolo11n.pt" 
```  
Result: [P5]phone_usage.csv    

#### (3) Age and Gender
```bash
python main.py --mode ag --source_video_path PATH/TO/VIDEO
```
Result: [P6]age_gender.csv  
Face detection (YuNet) on each archived pedestrian crop, then age/gender from InsightFace
`genderage.onnx`. Tracks without a detectable face are skipped. Ages are model estimates;
the statistics group them into life-stage bands.

#### (4) Clothing type analysis 
```bash
python main.py --mode clothing  --source_video_path PATH/TO/VIDEO --analysis_interval 1.0 --weights_yolo "yolo11n.pt" 
```
Result: [P8]clothing.csv  

#### (5) Personal belongings 
```bash
python main.py --mode belongings  --source_video_path PATH/TO/VIDEO --analysis_interval 1.0 --weights_yolo "yolo11n.pt" 
```
Result: [P9]pedestrian_belongings.csv   
### 2. Basic Funtions (Vehicle Analysis) 
#### (1) Vehicle Type
```bash
python main.py --mode vehicle_type  --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```  
Result: [V1]vehicle_type.csv

#### (2) Lane Detection
```bash
python main.py --mode lane --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```  
Result: [V5]lane_detection.csv  

#### (3) Different types of Vehicle Count 
```bash
python main.py --mode count_vehicle --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```  
Result: [V6]vehicle_count.csv

### 3. Basic Funtions (Environment Analysis) 
#### (1) Weather
```bash
python main.py --mode weather --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```  
Result: [E1]weather.csv  

#### (2) Traffic light
```bash
python main.py --mode light --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```  
Result: [E2]traffic_light.csv  

#### (3) Traffic sign 
```bash
python main.py --mode traffic_sign --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```
Result: [E3]traffic_sign.csv  

#### (4) Road Condition
```bash
python main.py --mode road_condition --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```
Result: [E4]road_condition.csv  

#### (5) Road Width
```bash
python main.py --mode width --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```
Result: [E5]road_width.csv  

#### (6) Day or Evening 
```bash
python main.py --mode daytime --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```
Result: [E6]daytime.csv  

#### (7) Crosswalk 
```bash
python main.py --mode crosswalk --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```
Result: [E7]crosswalk_detection.csv (one row per frame: `crosswalk_detected`, `crosswalk_boxes`) and,
as a by-product, [E10]scene_segmentation.csv.  
Since 2026-10 this uses Mask2Former trained on Mapillary Vistas (`modules/crosswalk/crosswalk_seg.py`):
the earlier YOLO detector was at chance against ground truth (see [`validation/`](validation/)). A frame
has a crosswalk when its pixel fraction reaches a threshold calibrated on JAAD (F1 0.91, ROC-AUC 0.95;
calibrated on Canada/Ukraine footage, so transfer to other cities is unverified). Needs `transformers`
and the weights (`$PEDX_HF_CACHE`, else the default Hugging Face cache; ~0.9 GB downloaded on first use).

#### (8) Accident
```bash
python main.py --mode accident --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```
Result: [E8]accident_detection.csv  

#### (9) Sidewalk
```bash
python main.py --mode sidewalk --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```
Result: [E9]sidewalk_detection.csv  
Weights should be downloaded from https://drive.usercontent.google.com/download?id=1X1uKaGENEBZamF6tOfx9eKLTIQLsBN5h&export=download&authuser=0

#### (10) Scene segmentation
```bash
python main.py --mode scene_seg --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```
Result: [E10]scene_segmentation.csv -- per analysed frame, the pixel fraction of crosswalk,
sidewalk, curb, road, traffic light, traffic sign, pothole, manhole and person from
Mask2Former trained on Mapillary Vistas (`facebook/mask2former-swin-large-mapillary-vistas-semantic`,
~0.15 s/frame on an RTX 4090), plus thresholded `*_present` flags. It is a candidate
replacement for the sidewalk detector too and is benchmarked in [`validation/`](validation/). Its
crosswalk output already replaced the old crosswalk detector (7); the other columns are not yet used
by the pipeline, and the sidewalk / traffic-light thresholds are still provisional.
Weights load from `$PEDX_HF_CACHE` (else the default Hugging Face cache).

### 4. Advanced Funtions
#### (1) Risky crossing analysis 
```bash
python main.py --mode risky --source_video_path PATH/TO/VIDEO
```
Result: [C1]risky_crossing.csv  
A crossing is scored only on frames where the signal state was actually observed (a real
light colour or an unambiguous sign); `risky` means crossing while the vehicle light is green.
Crossings with no observed signal are `NA` (undetermined), never "not risky" or "risky", and
`signal_coverage` says how much of each crossing was determinable. Always read the video-level
`risky_crossing_ratio` together with `risky_crossing_coverage`: the metric is still partly
confounded with traffic-light detector recall (see `statistics_inferential.py` output).
#### (2) Determine whether a pedestrian has crossed the road 
```bash
python main.py --mode cross_pede --source_video_path PATH/TO/VIDEO
```
Result: [C3]crossing_judge.csv  
This function is used to Determine and record whether each pedestrian in the video has crossed the road.
#### (3) Determine whether a pedestrian has used the crosswalk when crossing
```bash
python main.py --mode crosswalk_usage --source_video_path PATH/TO/VIDEO
```
Result: [C4]crosswalk_usage.csv  
This function is used to analyse whether a pedestrian use the crosswalk or not besed on the fact that he/she has crossed the street.
#### (4) Detect red light runner
```bash
python main.py --mode run_red --source_video_path PATH/TO/VIDEO
```
Result: [C5]red_light_runner.csv  
This function is used to analyse whether a pedestrian run the red light or not besed on the fact that he/she has crossed the street.
#### (5) Vehicle Count when crossing
```bash
python main.py --mode crossing_vehicle_count --source_video_path PATH/TO/VIDEO
```
Result: [C6]crossing_ve_count.csv  
This function is used to analyse how many different types of vehicles there are when a pedestrian crosses the street.
#### (6) Extract crossed pedestrian information
```bash
python main.py --mode personal_info --source_video_path PATH/TO/VIDEO
```
Result: [C7]crossing_pe_info.csv  
This function is used to extract the information of pedestrians who have crossed the streets, including the gender, the clothing type, and the personal belongings.
#### (7) Pedestrian on lane
```bash
python main.py --mode on_lane --source_video_path PATH/TO/VIDEO
```
Result: [C8]pedestrian_on_lane.csv  
This function is used to analyse whether a pedestrian walks too close to a vehicle.
#### (8) Extract crossed environment information
```bash
python main.py --mode env_info --source_video_path PATH/TO/VIDEO
```
Result: [C9]crossing_env_info.csv  
This function is used to extract the information of environment when a pedestrian has crossed the streets, including weather, daytime, accident or not, road condition.
#### (9) Nearby pedestrian count
```bash
python main.py --mode nearby --source_video_path PATH/TO/VIDEO
```
Result: [C10]nearby_count.csv  
This function is used to count how many people are around pedestrians who are crossing the road.

### 5. Summary Functions
#### (1) Extract all video information
```bash
python main.py --mode sum_video --source_video_path PATH/TO/VIDEO
```
Result: [A1]video_info.csv  
This function is used to extract and summary the information of whole video.
#### (2) Extract all crossed pedestrians information
```bash
python main.py --mode sum_pede --source_video_path PATH/TO/VIDEO
```
Result: [A2]pedestrian_info.csv   
This function is used to extract and summary the information of all crossed pedestrians from whole video.

### 6. Novel Behavioral Insights
Six insight modules consume the CSVs above (no video needed once the producers ran; all are
part of `single_all`/`mul_all` and unit-tested under `tests/`):

| Mode | Output | What it measures |
|------|--------|------------------|
| `pet` | [I1]pet_conflicts.csv | **Post-encroachment time** pedestrian↔vehicle surrogate-safety conflicts (PET < 1.5 s = severe); pure time gap in 1 m cells on the road |
| `vehicle_speed` | [V8]vehicle_speed.csv | Per-vehicle **metric speed profiles** (median/p85/max, at-crosswalk vs mid-block) with reliable flag |
| `headway` | [V11]headway_stats.csv | **Time-headway distribution** at the counting line: shifted-exponential fit, platoon fraction, flow |
| `signal_timing` | [P10]signal_timing.csv | **Phase-relative crossing starts**: anticipatory starts, startup latency, red-clearance exposure |
| `micro_events` | [P11]micro_events.csv | **Curb-dance hesitation**: aborted starts, mid-crossing freezes, evasive speed bursts |
| `groups` | [I2]/[I3] group CSVs | **Social groups & platooning**: co-moving clusters, leader/follower launch lags, group-vs-solo |

Supporting sidecars written by the producers: `[B0]video_meta.csv` (fps/width/height, survives video
deletion), `[V7]vehicle_tracks.csv` (dense per-frame vehicle trajectories), `[V10]line_crossing_events.csv`
(vehicle counting-line events; also reused by `crossing_vehicle_count` to skip its duplicate GPU pass).

## Dataset
https://github.com/Shaadalam9/pedestrians-in-youtube

## Run
```bash
python run.py --start_row 1 --start_step 1
```
| Argument       | Description                                                                 | Required     | Default |
|----------------|-----------------------------------------------------------------------------|--------------|---------|
| `--start_row`  | Specifies the row number to start processing from                           | No (Optional) | `1`     |
| `--start_step` | Specifies the processing step to start from (useful for resuming runs)      | No (Optional)         | `1`     |

**Possible values for `--start_step`:**

| Value | Meaning                        |
|-------|--------------------------------|
| `1`   | Download the video             |
| `2`   | Analyze the video and save results |
| `3`   | Delete the video               |

## Video Geolocation (Localization)

`--mode localize` estimates **where** a video was filmed (WGS84 latitude/longitude) from the
footage plus the city name, by wrapping the companion project
[Monocular-OSM-Localization](https://github.com/M-Colley/Monocular-OSM-Localization) — now a
**pip-installable package** (distribution `monocular-osm-localization`, import name
`monocular_osm`, console script `osm-localize`).

PedX runs it as a **subprocess** (`python -m monocular_osm.cli`, never imported) so its heavy
CV/geo pipeline stays in its own process. The interpreter is resolved from `--osm_python`, then
`$OSM_LOCALIZATION_PYTHON`, then PedX's own interpreter when `monocular_osm` is importable there.

Its stack (osmnx, open3d, geopandas, pycolmap) is large and most runs never localize, so it gets
its own environment. [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) has the commands. `ffmpeg` must
be on `PATH`.

> ### ⚠️ Set `MLY_TOKEN` — it is the single biggest accuracy lever
>
> The tool's default configuration localizes via dense **Mapillary** Visual Place Recognition,
> which needs a free access token. Without it the pipeline still runs, but silently falls back
> to the sparse tokenless KartaView source and — per the tool's own README — the GPS-free
> result **collapses to kilometre-scale error** instead of the ~30–156 m it reaches with a key.
>
> This is visible in our own data: the `confidence_spread_m` values in
> `summary_data/all_video_locations.csv` sit in the 4–14 km range with `confidence_level=low`,
> which is the tokenless fallback.
>
> Get one in ~2 min (free): [mapillary.com](https://www.mapillary.com/) → *Settings →
> Developers → Register an application* → copy the **Client Token** (starts with `MLY|`).
> ```bash
> setx MLY_TOKEN "MLY|xxxxxxxx|xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"     # Windows, persists
> export MLY_TOKEN="MLY|xxxxxxxx|xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"   # macOS/Linux
> ```
> PedX passes no `env=` to the subprocess, so the token is inherited automatically once set —
> no PedX flag or config change needed. The tool prints
> `-> mapillary source needs MLY_TOKEN env var; falling back to kartaview` when it is missing.

Run:
```bash
python main.py --mode localize --source_video_path PATH/TO/VIDEO --city "Ulm, Germany"
# batch (localizes each video after analysis, before deletion):
python run.py --localize
# aggregate all per-video results for the Visualizer:
python get_all_video_locations.py     # -> summary_data/all_video_locations.csv
```
Result: `[L1]localization.csv` per video (columns `lat`, `lon`, `confidence_level`,
`confidence_spread_m`, `street_names`, `status`, `candidates`). `--city` is inferred from
`mapping.csv` when omitted. The aggregated `summary_data/all_video_locations.csv` is imported
into PedX-Visualizer with `node scripts/import-video-coordinates.js` (see that repo's
`VIDEO_COORDINATES_SETUP.md`) so the Globe shows each video at its REAL estimated position.

> Localization is opt-in (`--localize` for `run.py`; not part of `single_all` / `mul_all`):
> it needs the video file present, the `monocular_osm` package installed, network, and
> `MLY_TOKEN` set for usable accuracy (see the callout above).

## Method for Adding New Modules

You can extend the toolbox by adding your own analysis module.  
Follow these steps:

### Step 1: Create the module
Build your function and save it in `./modules/NAME_OF_FUNCTION/`.  
For example, if you want to add a `emotion_estimation` function, you might create: `./modules/emotion/emotion_estimation.py`  

### Step 2: Import the function in `main.py`
Open `main.py` and add your function to the import section, e.g.:
```python
from modules.emotion.emotion_estimation import run_emotion_estimation
```
### Step 3: Add the mode to argparse

Find the parser.add_argument("--mode", ...) section in main.py.

Add your new mode to the choices list, for example:
```python
choices=["id_img", "waiting", ..., "emotion"]
```

### Step 4: Add the execution logic

In the if args.mode == ... block of main.py, add a new condition for your function:
```python
elif args.mode == "emotion":
    run_emotion_detection(
        video_path=args.source_video_path,
        analyze_interval_sec=args.analysis_interval
    )
```

### Step 5: Run your new module

You can now call your new function from the command line:
```bash
python main.py --mode emotion --source_video_path PATH/TO/VIDEO --analysis_interval 1.0
```

## Method for Analyzing the Final Results

``` bash
python get_all_pede_info.py
python get_all_video_info.py
python statistics_with_pdf_save.py   # descriptive tables + PDFs
python statistics_inferential.py     # variance partition + adjusted associations
```

Both aggregators skip incomplete analysis folders (listed in
`summary_data/incomplete_videos.csv`) and join cities to `mapping.csv` by a normalised name,
so crawler slugs like `NewYork1` resolve to "New York".

**Descriptive statistics** (`statistics_with_pdf_save.py`). Pedestrians are clustered in
cities, so every group rate is published with its `n`, its number of cities, and a
cluster-bootstrap 95% CI (cities resampled). Cells resting on fewer than 10 observations or
2 cities are left blank. Continent tables weight cities equally. `crossing_stats.csv`
separates the measured crossing speed from the externally imported city constants.
City-level correlations are computed on one row per city (`city_correlations.csv`, with
BH-FDR q-values).

**Inferential statistics** (`statistics_inferential.py`):
- `inferential_variance_partition.csv` -- how much of each behaviour varies between cities
  (mixed models; latent-scale ICC for 0/1 outcomes), unadjusted and adjusted for the design
  covariates (tracking era, traffic-light detector recall).
- `inferential_associations.csv` / `inferential_forest.pdf` -- adjusted associations of
  pedestrian and scene attributes with red-light running, risky crossing and crossing speed
  (GEE with city clusters and bias-reduced SEs; linear mixed model for speed), with
  BH-FDR q-values.

`summary_data/provenance.json` records the git state, thresholds and sample sizes of each
aggregation run.

## Validation against ground truth

[`validation/`](validation/) benchmarks the detectors against the JAAD dataset (346
labelled dashcam clips): weather, day/night, traffic light, crosswalk (current detector vs
Mask2Former), pedestrian detection, crossing, ego-motion, looking behaviour and age/gender.
See [`validation/README.md`](validation/README.md) and `validation/results/JAAD_REPORT.md`.
