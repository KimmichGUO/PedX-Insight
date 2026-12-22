"""Dependency-aware execution with durable, verifiable per-video manifests."""
import csv
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

from modules.paths import RESULTS_ROOT
from modules.provenance import git_state, record_mode_run, utc_now

MANIFEST_NAME = "[A0]run_manifest.json"
LOCK_NAME = "[A0]run.lock"
OWNER_NAME = "[A0]run_owner.json"
# mode: (prerequisites, outputs). Empty CSVs are valid; missing headers are not.
STAGES = {
    "id_img": ((), ("[B0]video_meta.csv", "[B1]tracked_pedestrians.csv", "[B2]dense_tracks.csv", "pedestrian_img")),
    "ego": (("id_img",), ("[B3]ego_motion.csv",)),
    "waiting": (("id_img", "ego"), ("[P3]waiting_time.csv",)),
    "phone": (("id_img",), ("[P5]phone_usage.csv",)),
    "ag": (("id_img",), ("[P6]age_gender.csv",)),
    "clothing": (("id_img",), ("[P8]clothing.csv",)),
    "belongings": (("id_img",), ("[P9]pedestrian_belongings.csv",)),
    "vehicle_type": ((), ("[V1]vehicle_type.csv",)),
    "lane": ((), ("[V5]lane_detection.csv",)),
    "count_vehicle": ((), ("[V6]vehicle_count.csv", "[V7]vehicle_tracks.csv", "[V10]line_crossing_events.csv")),
    "weather": ((), ("[E1]weather.csv",)),
    "light": ((), ("[E2]traffic_light.csv",)),
    "traffic_sign": ((), ("[E3]traffic_sign.csv",)),
    "road_condition": ((), ("[E4]road_condition.csv",)),
    "width": ((), ("[E5]road_width.csv",)),
    "daytime": ((), ("[E6]daytime.csv",)),
    "crosswalk": ((), ("[E7]crosswalk_detection.csv", "[E10]scene_segmentation.csv")),
    "accident": ((), ("[E8]accident_detection.csv",)),
    "sidewalk": ((), ("[E9]sidewalk_detection.csv",)),
    "cross_pede": (("id_img", "sidewalk"), ("[C3]crossing_judge.csv",)),
    "scale": (("crosswalk",), ("[S2]scale_calibration.csv",)),
    "speed": (("id_img", "ego", "cross_pede", "scale", "lane"), ("[S1]pedestrian_speed.csv",)),
    "pose": (("id_img", "cross_pede"), ("[P12]pose_behavior.csv",)),
    "risky": (("cross_pede", "light", "traffic_sign", "crosswalk"), ("[C1]risky_crossing.csv",)),
    "crosswalk_usage": (("cross_pede", "crosswalk"), ("[C4]crosswalk_usage.csv",)),
    "run_red": (("cross_pede", "light"), ("[C5]red_light_runner.csv",)),
    "crossing_vehicle_count": (("cross_pede", "count_vehicle"), ("[C6]crossing_ve_count.csv",)),
    "on_lane": (("id_img", "lane"), ("[C8]pedestrian_on_lane.csv",)),
    "nearby": (("id_img", "cross_pede"), ("[C10]nearby_count.csv",)),
    "vehicle_speed": (("count_vehicle", "ego", "scale", "lane"), ("[V8]vehicle_speed.csv",)),
    "pet": (("vehicle_speed", "cross_pede", "speed"), ("[I1]pet_conflicts.csv",)),
    "headway": (("id_img", "count_vehicle"), ("[V11]headway_stats.csv",)),
    "signal_timing": (("cross_pede", "light"), ("[P10]signal_timing.csv",)),
    "micro_events": (("speed", "risky", "crossing_vehicle_count"), ("[P11]micro_events.csv",)),
    "groups": (("speed", "cross_pede"), ("[I2]pedestrian_groups.csv", "[I3]group_crossings.csv")),
    "personal_info": (("nearby", "risky", "run_red", "crosswalk_usage", "ag", "phone", "clothing", "belongings", "speed"), ("[C7]crossing_pe_info.csv",)),
    "env_info": (("cross_pede", "weather", "daytime", "traffic_sign", "width", "road_condition", "crosswalk", "accident", "sidewalk", "vehicle_type"), ("[C9]crossing_env_info.csv",)),
}
_ANALYSIS = tuple(STAGES)
STAGES["sum_video"] = (_ANALYSIS, ("[A1]video_info.csv",))
STAGES["sum_pede"] = (("personal_info", "env_info"), ("[A2]pedestrian_info.csv",))
# Modes that decode the source video. Every other mode only reads CSV files.
VIDEO_MODES = {"id_img", "ego", "phone", "clothing", "belongings", "vehicle_type", "lane",
               "count_vehicle", "weather", "light", "traffic_sign", "road_condition", "daytime",
               "crosswalk", "accident", "sidewalk", "pose", "scene_seg", "localize"}
PROFILES = {
    "single_all": tuple(STAGES), "mul_all": tuple(STAGES),
    "pedestrian": ("waiting", "speed", "phone", "ag", "clothing", "belongings"),
    "vehicle": ("vehicle_type", "lane", "count_vehicle"),
    "environment": ("weather", "light", "traffic_sign", "road_condition", "width", "daytime", "crosswalk", "accident", "sidewalk"),
}


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def retry_locked(action, attempts=60, delay=0.05):
    """Retry while another process holds the file open, which Windows reports as PermissionError."""
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


@contextmanager
def file_lock(path, timeout=30.0):
    """Block until this process owns `path`. Serialises read-modify-write between stages."""
    deadline = time.monotonic() + timeout
    with open(path, "a+b", buffering=0) as stream:
        while True:
            try:
                _os_lock(stream)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        try:
            yield
        finally:
            _os_lock(stream, release=True)


def _os_lock(stream, *, release=False):
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK if release else msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN if release else fcntl.LOCK_EX | fcntl.LOCK_NB)


def _check_child_leases(folder):
    leases = Path(folder) / ".pipeline_children"
    if not leases.exists():
        return
    for child in leases.iterdir():
        path = child / LOCK_NAME
        if child.is_symlink() or not path.resolve().is_relative_to(Path(folder).resolve()):
            raise ValueError("Child lease path escapes the result folder")
        if not path.is_file():
            continue
        with open(path, "r+b", buffering=0) as stream:
            try:
                _os_lock(stream)
            except OSError as error:
                raise RuntimeError("Video still has an active pipeline child; wait for its PID to exit") from error
            else:
                _os_lock(stream, release=True)


@contextmanager
def video_lock(folder, run_id, *, check_children=True):
    """OS-owned lock; crashed PIDs release automatically. Keep the inode after unlock."""
    path = Path(folder) / LOCK_NAME
    owner_path = Path(folder) / OWNER_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Video lock must not be a symlink")
    stream = open(path, "a+b", buffering=0)
    acquired, owner = False, {}
    try:
        if path.stat().st_size == 0:
            stream.write(b"\n")
        stream.seek(0)
        try:
            _os_lock(stream)
            acquired = True
        except OSError as error:
            raise RuntimeError(f"Video analysis is already owned by another process: {path}") from error
        try:
            previous = json.loads(owner_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError):
            previous = {}
        owner = {"pid": os.getpid(), "host": socket.gethostname(), "run_id": run_id,
                 "status": "active", "started_at": utc_now()}
        if isinstance(previous, dict) and previous.get("status") == "active":
            owner["recovered_owner"] = {key: previous.get(key) for key in ("pid", "host", "run_id")}
        atomic_json(owner_path, owner)
        if check_children:
            _check_child_leases(folder)
        yield owner
    finally:
        try:
            if acquired:
                owner.update(status="released", released_at=utc_now())
                atomic_json(owner_path, owner)
        finally:
            try:
                if acquired:
                    _os_lock(stream, release=True)
            finally:
                stream.close()


def _runtime_versions():
    names = ("numpy", "pandas", "opencv-python", "torch", "torchvision", "ultralytics",
             "transformers", "scipy", "statsmodels", "lap", "Shapely",
             "scikit-learn")
    versions = {"python": sys.version.split()[0], "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    for name in names:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Implicit None on return values.*", category=DeprecationWarning)
                versions[name] = metadata.version(name)
        except (metadata.PackageNotFoundError, KeyError):
            versions[name] = None
    return versions


def _clip_bound(name):
    value = os.environ.get(name)
    if not value:
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


def _directory_record(path):
    path = Path(path)
    digest, files = hashlib.sha256(), 0
    for child in sorted(path.rglob("*"), key=lambda value: value.relative_to(path).as_posix()):
        if child.is_symlink():
            raise ValueError(f"Output directory contains a symlink: {child}")
        if child.is_file():
            digest.update(json.dumps([child.relative_to(path).as_posix(), file_hash(child)]).encode("utf-8"))
            files += 1
    return {"kind": "directory", "sha256": digest.hexdigest(), "files": files}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        retry_locked(lambda: os.replace(temp, path))
    finally:
        temp.unlink(missing_ok=True)


def read_manifest(folder):
    path = Path(folder) / MANIFEST_NAME
    if not path.exists():
        return None
    try:
        result = json.loads(retry_locked(lambda: path.read_text(encoding="utf-8")))
        return result if isinstance(result, dict) else {"status": "invalid", "error": "run manifest is not an object"}
    except (ValueError, OSError):
        return {"status": "invalid", "error": "unreadable run manifest"}


def build_plan(profile):
    """Stages of a profile and their prerequisites, each one after everything it needs."""
    return _with_prerequisites(PROFILES.get(profile, (profile,)))


def _with_prerequisites(modes):
    result, visiting = [], set()
    def visit(mode):
        if mode in result:
            return
        if mode in visiting or mode not in STAGES:
            raise ValueError(f"Invalid pipeline dependency: {mode}")
        visiting.add(mode)
        for dependency in STAGES[mode][0]:
            visit(dependency)
        visiting.remove(mode)
        result.append(mode)
    for mode in modes:
        visit(mode)
    return result


def output_record(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"Output must not be a symlink: {path}")
    if path.name == "pedestrian_img" and not path.is_dir():
        raise ValueError("Pedestrian crop output must be a directory")
    if path.is_dir():
        if path.suffix.lower() == ".csv":
            raise ValueError(f"CSV output is a directory: {path}")
        return _directory_record(path)
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        columns = next(reader, None)
        if not columns or not any(columns):
            raise ValueError(f"CSV has no header: {path}")
        required = {
            "[B0]video_meta.csv": {"fps", "total_frames", "width", "height"},
            "[B1]tracked_pedestrians.csv": {"track_id", "frame_id", "timestamp", "x1", "y1", "x2", "y2"},
            "[B2]dense_tracks.csv": {"track_id", "frame_id", "timestamp", "x1", "y1", "x2", "y2"},
            "[C3]crossing_judge.csv": {"track_id", "crossed", "started_frame", "ended_frame"},
            "[E1]weather.csv": {"frame_id", "weather_label"},
            "[E2]traffic_light.csv": {"frame_id", "main_light_color"},
            "[E7]crosswalk_detection.csv": {"frame_id", "crosswalk_detected", "crosswalk_boxes"},
            "[V6]vehicle_count.csv": {"Vehicle_Type", "Count"},
            "[A1]video_info.csv": {"metric", "value"},
            "[A2]pedestrian_info.csv": {"track_id", "crossed"},
        }.get(Path(path).name, set())
        if not required.issubset(columns):
            raise ValueError(f"Missing columns in {path}: {sorted(required - set(columns))}")
        rows = sum(1 for _ in reader)
    return {"sha256": file_hash(path), "columns": columns, "rows": rows}


def stage_current(folder, stage):
    if not isinstance(stage, dict) or stage.get("status") != "complete" or not isinstance(stage.get("outputs"), dict) or not stage["outputs"]:
        return False
    outputs = stage["outputs"]
    owners = [name for name, (_, expected) in STAGES.items() if set(outputs).intersection(expected)]
    if len(owners) != 1 or set(outputs) != set(STAGES[owners[0]][1]):
        return False
    for name, record in outputs.items():
        if not isinstance(record, dict):
            return False
        path = Path(folder) / name
        if path.is_symlink():
            return False
        if name == "pedestrian_img" and record.get("kind") != "directory":
            return False
        try:
            actual = _directory_record(path) if record.get("kind") == "directory" and path.is_dir() else {"sha256": file_hash(path)}
            if actual["sha256"] != record.get("sha256"):
                return False
        except (OSError, ValueError):
            return False
    return True


def source_digest(repo):
    """Hash of the code and tracker settings that determine the outputs.

    Tests, validation and maintenance scripts never run inside a stage. Package versions are
    recorded separately by `_runtime_versions`.
    """
    digest = hashlib.sha256()
    paths = []
    skip = {".git", ".venv", "venv", "external", "analysis_results", "analysis_results_legacy_archive", "osm_localization_cache", "SGDepth", "__pycache__", "tests", "validation", "scripts"}
    for directory, dirs, names in os.walk(repo):
        dirs[:] = [name for name in dirs if name not in skip]
        paths.extend(Path(directory) / name for name in names if name.endswith(".py"))
    for path in sorted(paths):
        relative = path.relative_to(repo)
        digest.update(relative.as_posix().encode())
        digest.update(path.read_bytes())
    for name in ("mybotsort.yaml", "mybytetrack.yaml"):
        path = Path(repo) / name
        if path.exists():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def invalidate_standalone_run(video_path, mode):
    if mode == "localize":
        return
    folder = Path(RESULTS_ROOT) / Path(video_path).stem
    manifest = read_manifest(folder)
    child_id = os.environ.get("PEDX_PIPELINE_RUN_ID")
    if child_id:
        try:
            owner = json.loads((folder / OWNER_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            owner = {}
        if not manifest or not isinstance(owner, dict) or manifest.get("run_id") != child_id or manifest.get("status") != "running" or owner.get("run_id") != child_id or owner.get("status") != "active":
            raise RuntimeError("Pipeline child does not own the active video run")
        return
    if manifest:
        manifest.update(status="stale", invalidated_at=utc_now(), invalidated_by=mode)
        atomic_json(folder / MANIFEST_NAME, manifest)


@contextmanager
def standalone_run(video_path, mode):
    if mode == "localize":
        invalidate_standalone_run(video_path, mode)
        yield
        return
    folder = Path(RESULTS_ROOT) / Path(video_path).stem
    child_id = os.environ.get("PEDX_PIPELINE_RUN_ID")
    if child_id:
        invalidate_standalone_run(video_path, mode)
        # Keep an OS lease in the child too: killing only the parent cannot allow a
        # new analysis to overlap a still-running orphan detector subprocess.
        lease = folder / ".pipeline_children" / f"{child_id}_{os.getpid()}"
        with video_lock(lease, child_id, check_children=False):
            invalidate_standalone_run(video_path, mode)
            yield
        return
    standalone_id = uuid.uuid4().hex
    with video_lock(folder, standalone_id):
        invalidate_standalone_run(video_path, mode)
        if mode == "id_img":
            archive = folder / ".previous" / standalone_id
            if not archive.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Archive path escapes the video result folder")
            for name in STAGES["id_img"][1]:
                old_output = folder / name
                if old_output.exists() or old_output.is_symlink():
                    if old_output.is_symlink() or not old_output.resolve().is_relative_to(folder.resolve()):
                        raise ValueError("Output archive target escapes the video result folder")
                    archive.mkdir(parents=True, exist_ok=True)
                    os.replace(old_output, archive / name)
        yield


def default_workers():
    """Concurrent stages: `PEDX_PIPELINE_WORKERS`, else up to 4 on machines with enough cores."""
    value = os.environ.get("PEDX_PIPELINE_WORKERS")
    if value:
        return max(1, int(value))
    return max(1, min(4, (os.cpu_count() or 1) // 4))


class _StageProcesses:
    """Runs stage commands and prints the output of each one as a single block."""

    def __init__(self):
        self.active = set()

    def __call__(self, command, cwd, env):
        with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as process:
            self.active.add(process)
            try:
                output, _ = process.communicate()
            finally:
                self.active.discard(process)
        encoding = sys.stdout.encoding or "utf-8"
        text = output.decode("utf-8", "replace").encode(encoding, "replace").decode(encoding)
        print(text, end="", flush=True)
        return subprocess.CompletedProcess(command, process.returncode)

    def terminate(self):
        for process in list(self.active):
            process.terminate()


def _launch_order(plan):
    """Stages that unblock the most work first. This keeps the longest chain running."""
    dependents = {mode: sum(mode in _with_prerequisites([other]) for other in plan) for mode in plan}
    return sorted(plan, key=lambda mode: -dependents[mode])


def _check_crops(folder):
    """[P6] reads the crops, so tracked pedestrians without crops mean a failed stage."""
    with open(folder / "[B1]tracked_pedestrians.csv", newline="", encoding="utf-8-sig") as stream:
        tracked = sum(1 for _ in stream) > 1
    if tracked and not any((folder / "pedestrian_img").rglob("*.png")):
        raise ValueError("Pedestrians were tracked but no crop was written")


def execute_pipeline(video_path, profile, interval=1.0, weights="yolo11n.pt", *,
                     resume=False, runner=None, results_root=None, repo=None, workers=1):
    """Run a profile and return its manifest.

    Each stage is a separate process. Up to `workers` stages run at the same time when their
    prerequisites are complete; the outputs do not depend on the number of workers.
    """
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("Analysis interval must be finite and positive")
    if workers < 1:
        raise ValueError("At least one pipeline worker is required")
    video_path = Path(video_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    folder = Path(results_root or RESULTS_ROOT) / video_path.stem
    run_id = uuid.uuid4().hex
    with video_lock(folder, run_id):
        return _execute_pipeline(video_path, profile, interval, weights, resume=resume,
                                 runner=runner, folder=folder, repo=repo, run_id=run_id,
                                 workers=workers)


def _configuration(video_path, interval, weights, repo, folder):
    """Everything besides the profile that determines the outputs of a run."""
    from modules.provenance import manifest_digest, weights_manifest
    mapping, assets = repo / "mapping.csv", folder / "[A0]model_assets.json"
    config = {"analysis_interval": interval, "weights_yolo": weights,
              "source_sha256": file_hash(video_path), "source_code_sha256": source_digest(repo),
              "mapping_sha256": file_hash(mapping) if mapping.is_file() else None,
              "runtime_versions": _runtime_versions(),
              "clip_start_seconds": _clip_bound("PEDX_CLIP_START_SECONDS"),
              "clip_end_seconds": _clip_bound("PEDX_CLIP_END_SECONDS")}
    if config["clip_start_seconds"] is not None and config["clip_end_seconds"] is not None and config["clip_end_seconds"] <= config["clip_start_seconds"]:
        raise ValueError("Clip end must be later than clip start")
    weight_path = Path(weights).expanduser()
    if not weight_path.is_absolute():
        weight_path = repo / weight_path
    config["explicit_weights_sha256"] = file_hash(weight_path) if weight_path.is_file() else None
    config["model_assets_sha256"] = file_hash(assets) if assets.is_file() else None
    config["scene_model_revision"] = os.environ.get("PEDX_SCENE_MODEL_REVISION") or "4772b6bf101d91f2534c106dc524d906aeb3c68a"
    if len(config["scene_model_revision"]) != 40 or any(char not in "0123456789abcdefABCDEF" for char in config["scene_model_revision"]):
        raise ValueError("PEDX_SCENE_MODEL_REVISION must identify an immutable 40-character commit")
    available_weights = weights_manifest()
    config["weights_digest"] = manifest_digest(available_weights)
    return config, available_weights


def _reusable_stages(previous, config):
    """Completed stages of an earlier run with the same inputs.

    `model_assets_sha256` is left out of the comparison: stages write that file, so an
    interrupted run never records its final hash.
    """
    def inputs(value):
        return {key: item for key, item in (value or {}).items() if key != "model_assets_sha256"}
    if inputs(previous.get("configuration")) != inputs(config):
        return {}
    stages = {**previous.get("carried_stages", {}), **previous.get("stages", {})}
    return {name: stage for name, stage in stages.items()
            if name in STAGES and isinstance(stage, dict) and stage.get("status") == "complete"}


def _execute_pipeline(video_path, profile, interval, weights, *, resume, runner, folder, repo,
                      run_id, workers):
    processes = _StageProcesses()
    runner = runner or (processes if workers > 1 else subprocess.run)
    repo = Path(repo or Path(__file__).resolve().parents[1])
    folder.mkdir(parents=True, exist_ok=True)
    plan = build_plan(profile)
    config, initial_weights = _configuration(video_path, interval, weights, repo, folder)
    previous = read_manifest(folder) or {}
    carried = _reusable_stages(previous, config) if resume else {}
    git = git_state()
    # carried_stages keeps verified results of an earlier run until this run reaches them, so
    # that a second interruption does not lose them.
    manifest = {"schema_version": 1, "run_id": run_id, "status": "running",
                "profile": profile, "configuration": config, "source_video": str(video_path),
                "started_at": utc_now(), "git_sha": git[0], "workers": workers, "stages": {},
                "carried_stages": carried}
    stages = manifest["stages"]
    archive = folder / ".previous" / run_id
    env = dict(os.environ, PEDX_PIPELINE_RUN_ID=run_id, PYTHONUTF8="1",
               PEDX_RESULTS_ROOT=str(folder.parent.resolve()), PEDX_SOURCE_SHA256=config["source_sha256"])

    def save():
        atomic_json(folder / MANIFEST_NAME, manifest)

    def archive_output(name):
        old_output = folder / name
        if old_output.exists() or old_output.is_symlink():
            if old_output.is_symlink() or not old_output.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Output archive target escapes the video result folder")
            archive.mkdir(parents=True, exist_ok=True)
            retry_locked(lambda: os.replace(old_output, archive / name))

    def execute(mode):
        command = [sys.executable, str(repo / "main.py"), "--mode", mode,
                   "--source_video_path", str(video_path), "--analysis_interval", str(interval),
                   "--weights_yolo", weights]
        begun = time.monotonic()
        return runner(command, cwd=str(repo), env=env), round(time.monotonic() - begun, 3)

    def finish(mode, future):
        stage = stages[mode]
        try:
            result, stage["seconds"] = future.result()
            current = read_manifest(folder) or {}
            if current.get("run_id") != run_id or current.get("status") != "running":
                raise RuntimeError("Pipeline ownership changed while a stage was executing")
            if result.returncode:
                raise RuntimeError(f"exited with status {result.returncode}")
            outputs = {name: output_record(folder / name) for name in STAGES[mode][1]}
            if mode == "id_img":
                _check_crops(folder)
            stage.update(status="complete", outputs=outputs)
            record_mode_run(video_path, mode, stage["started_at"], output_dir=folder, git=git,
                            source_sha256=config["source_sha256"], run_id=run_id,
                            parameters={"mode": mode, "source_video_path": str(video_path),
                                        "analysis_interval": interval, "weights_yolo": weights})
        except Exception as error:
            stage.update(status="failed", error=str(error))
            print(f"[FAIL] {mode}: {error}", flush=True)
        stage["finished_at"] = utc_now()
        save()

    save()
    started = time.monotonic()
    unchanged_resume = False
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending, running = (_launch_order(plan) if workers > 1 else list(plan)), {}
            try:
                while pending or running:
                    settled = False
                    for mode in list(pending):
                        dependencies = STAGES[mode][0]
                        states = [stages.get(dep, {}).get("status", "running") for dep in dependencies]
                        if "running" in states:
                            continue
                        if any(state != "complete" for state in states):
                            stages[mode] = {"status": "blocked", "dependencies": [
                                dep for dep, state in zip(dependencies, states) if state != "complete"]}
                        elif (all(stages[dep].get("reused") for dep in dependencies)
                              and stage_current(folder, carried.get(mode))):
                            stages[mode] = {**carried[mode], "reused": True}
                        elif len(running) < workers:
                            # A stage that runs again makes every result derived from it stale.
                            for name in [name for name in carried if mode in _with_prerequisites([name])]:
                                del carried[name]
                            # [A3] describes the timing of an earlier execution.
                            archive_output("[A3]analysis_time.csv")
                            for name in STAGES[mode][1]:
                                archive_output(name)
                            print(f"[pipeline] {mode}", flush=True)
                            stages[mode] = {"status": "running", "started_at": utc_now()}
                        else:
                            continue
                        carried.pop(mode, None)
                        pending.remove(mode)
                        save()
                        settled = True
                        if stages[mode]["status"] == "running":
                            running[pool.submit(execute, mode)] = mode
                    if not settled:
                        # The timeout lets the main thread handle Ctrl-C on Windows.
                        for future in wait(running, timeout=1, return_when=FIRST_COMPLETED)[0]:
                            finish(running.pop(future), future)
            except BaseException:
                processes.terminate()
                raise
        # Results outside this profile stay valid unless a stage above replaced their inputs.
        for name in [name for name in _with_prerequisites(STAGES) if name in carried]:
            if (all(stages.get(dep, {}).get("status") == "complete" for dep in STAGES[name][0])
                    and stage_current(folder, carried[name])):
                stages[name] = {**carried[name], "reused": True}
        del manifest["carried_stages"]
        failed = [name for name, stage in stages.items() if stage["status"] != "complete"]
        manifest["status"] = "failed" if failed else ("complete" if set(stages) == set(STAGES) else "partial")
        manifest["failed_stages"] = failed
        final_config, final_weights = _configuration(video_path, interval, weights, repo, folder)
        produced = {"weights_digest", "explicit_weights_sha256", "model_assets_sha256"}
        if (any(final_config[key] != value for key, value in config.items() if key not in produced)
                or any(final_weights.get(name) != value for name, value in initial_weights.items())
                or config["explicit_weights_sha256"] not in (None, final_config["explicit_weights_sha256"])):
            manifest.update(status="failed", error="Source, code, mapping, runtime, or existing weights changed during this run")
        else:
            config.update({key: final_config[key] for key in produced})
            unchanged_resume = (previous.get("status") == "complete" and bool(plan)
                                and all(stage.get("reused") for stage in stages.values()))
            if unchanged_resume:
                # A verification-only resume did not create new observations/timings.
                for key in ("run_id", "profile", "workers", "started_at", "finished_at", "seconds"):
                    manifest[key] = previous.get(key)
    except BaseException:
        manifest["status"] = "interrupted"
        raise
    finally:
        if unchanged_resume:
            manifest.update(last_verified_at=utc_now(), verification_run_id=run_id,
                            verification_seconds=round(time.monotonic() - started, 3))
        else:
            manifest.update(finished_at=utc_now(), seconds=round(time.monotonic() - started, 3))
        save()
    # Every child has exited, so their leases carry no information any more.
    shutil.rmtree(folder / ".pipeline_children", ignore_errors=True)
    return manifest
