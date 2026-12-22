# Environment

`pyproject.toml` declares the dependencies and `uv.lock` pins every transitive artifact by SHA-256. The lock covers Linux and Windows on x86-64, Python 3.12 to 3.15, and two Torch builds. Install [uv](https://docs.astral.sh/uv/) and choose exactly one Torch build.

```powershell
uv sync --locked --extra cu132 --python 3.15   # NVIDIA GPU, driver with CUDA 13.2 support or newer
uv sync --locked --extra cpu --python 3.15     # no GPU, and the profile CI uses
uv run python scripts/check_environment.py --imports --strict
```

`uv sync` creates `.venv` in the repository. Set `UV_PROJECT_ENVIRONMENT` to place it elsewhere. The nightly publisher reads its interpreter from `PEDX_PYTHON`.

FFmpeg and Node.js 22 or newer must be on `PATH` for downloads. The default `download` dependency group installs `yt-dlp` together with its matching `yt-dlp-ejs` solver.

## Rules

- Only `opencv-python` may provide `cv2`. The contrib and headless distributions overwrite the same files, and a mixed installation lost `cv2.destroyAllWindows` in October 2026. `scripts/check_environment.py` fails when more than one provider is present.
- Recreate a damaged environment. Repairing a shared interpreter in place caused the metadata damage recorded in October 2026.
- `paddlex` must stay out. It caps NumPy below 2.4 and pins OpenCV 4.10.

## Upgrading

```powershell
uv lock --upgrade
uv sync --extra cpu
uv run pytest -q
```

Raise the lower bounds in `pyproject.toml` when the code relies on a new release. A detector or tracker release can change measurements without failing a test, so compare detector outputs before and after upgrading `torch`, `ultralytics`, `transformers` or `opencv-python`. `validation/README.md` describes the JAAD benchmark for this purpose. Dependabot proposes weekly upgrades, and CI tests both platforms.

## Tests

```powershell
uv run pytest -q -m "not needs_weights"   # offline, synthetic data, no model downloads
uv run pytest -q                          # also runs the tests that need local model weights
```

A passing suite establishes that the offline logic works in that environment. Detector accuracy is measured separately in `validation/`.

## Localization companion

`--mode localize` runs [Monocular-OSM-Localization](https://github.com/M-Colley/Monocular-OSM-Localization) as a subprocess. Its geospatial stack is large, so it gets its own environment. It resolves from wheels on Python 3.12 to 3.14; Open3D has no wheel for 3.15 yet.

```powershell
uv venv --python 3.12 "$env:LOCALAPPDATA\PedX\environments\osm"
uv pip install --python "$env:LOCALAPPDATA\PedX\environments\osm" "monocular-osm-localization @ git+https://github.com/M-Colley/Monocular-OSM-Localization.git@0.1.2"
setx OSM_LOCALIZATION_PYTHON "$env:LOCALAPPDATA\PedX\environments\osm\Scripts\python.exe"
```
