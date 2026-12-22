"""Dependency drift is reported explicitly, including damaged metadata and cv2 collisions."""
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import check_environment as environment


def test_drift_is_reported_without_hiding_invalid_metadata(tmp_path, monkeypatch):
    project = tmp_path / "pyproject.toml"
    project.write_text('[project]\ndependencies = ["numpy>=2.5.1", "Pillow>=12.3.0"]\n'
                       '[project.optional-dependencies]\ncpu = ["statsmodels>=0.15.0"]\n', encoding="utf-8")
    observed = {"numpy": "2.5.3", "Pillow": "10.4.0", "statsmodels": None,
                "opencv-python": "5.0.0.93", "opencv-contrib-python": "5.0.0.93"}
    def version(name):
        if name in observed:
            return observed[name]
        raise metadata.PackageNotFoundError(name)
    monkeypatch.setattr(environment.metadata, "version", version)
    report = environment.inspect_environment(project)
    assert len(report["errors"]) == 3
    assert any("Pillow" in error for error in report["errors"])
    assert any("statsmodels" in error for error in report["errors"])
    assert len(report["cv2_providers"]) == 2
    assert report["imported"] == []


def test_clean_profile_accepts_single_provider_and_valid_versions(tmp_path, monkeypatch):
    project = tmp_path / "pyproject.toml"
    project.write_text('[project]\ndependencies = ["numpy>=2.5.1", "opencv-python>=5.0.0.93"]\n', encoding="utf-8")
    def version(name):
        if name == "numpy":
            return "2.5.3"
        if name == "opencv-python":
            return "5.0.0.93"
        raise metadata.PackageNotFoundError(name)
    monkeypatch.setattr(environment.metadata, "version", version)
    assert not environment.inspect_environment(project)["errors"]


def test_declared_requirements_are_locked():
    """The lock must cover every direct requirement at a version the project accepts."""
    import tomllib

    from packaging.requirements import Requirement
    root = Path(environment.__file__).resolve().parents[1]
    locked = {}
    for package in tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]:
        locked.setdefault(package["name"], []).append(package.get("version"))
    for line in environment.declared_requirements():
        requirement = Requirement(line)
        versions = locked[requirement.name.lower()]
        assert all(requirement.specifier.contains(version, prereleases=True) for version in versions)
