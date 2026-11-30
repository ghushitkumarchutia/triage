import hashlib
import io
import json
import platform
import re
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TypedDict, cast

import joblib
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from triage.routing import ROUTES, Route, RoutingPolicy

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
_PACKAGES = (
    "scikit-learn",
    "numpy",
    "scipy",
    "joblib",
    "pandas",
    "threadpoolctl",
    "narwhals",
)


class Manifest(TypedDict):
    run_id: str
    model: str
    model_parameters: dict[str, object]
    pipeline_sha256: str
    seed: int
    fold_count: int
    input_checksums: dict[str, str]
    software_versions: dict[str, str]
    label_order: list[str]
    routing_map: dict[str, Route]
    policy: RoutingPolicy


@dataclass(frozen=True)
class Release:
    manifest: Manifest
    pipeline: Pipeline


def release_path(run_id: str, artifacts_dir: Path = ARTIFACTS_DIR) -> Path:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id) is None:
        raise ValueError(
            "Use a run ID of 1–64 letters, digits, hyphens or underscores."
        )
    path = artifacts_dir / run_id
    if path.is_symlink():
        raise ValueError(
            f"{run_id}: the release directory must be local to {artifacts_dir}"
        )
    return path


def software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        **{package: version(package) for package in _PACKAGES},
    }


def _artifact_bytes(path: Path) -> bytes:
    if path.is_symlink():
        raise ValueError(f"{path.name} must be a local file in its release directory")
    return path.read_bytes()


def load_manifest(run_id: str, artifacts_dir: Path = ARTIFACTS_DIR) -> Manifest:
    path = release_path(run_id, artifacts_dir) / "manifest.json"
    try:
        manifest = json.loads(_artifact_bytes(path))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{run_id}: invalid release manifest") from error
    if not isinstance(manifest, dict) or manifest.get("run_id") != run_id:
        raise ValueError(f"{run_id}: manifest run ID mismatch")

    labels = manifest.get("label_order")
    routes = manifest.get("routing_map")
    if (
        not isinstance(labels, list)
        or len(labels) != len(ROUTES)
        or not all(isinstance(label, str) for label in labels)
        or set(labels) != set(ROUTES)
        or not isinstance(routes, dict)
        or set(routes) != set(labels)
        or not all(
            isinstance(route, dict)
            and all(
                isinstance(route.get(key), str) and route[key].strip()
                for key in ("display_name", "department")
            )
            for route in routes.values()
        )
    ):
        raise ValueError(
            f"{run_id}: manifest must define the seven labels and their teams"
        )

    policy = manifest.get("policy")
    if not isinstance(policy, dict):
        raise ValueError(f"{run_id}: missing routing policy")
    mode, threshold = policy.get("mode"), policy.get("threshold")
    if "threshold" not in policy or not (
        (mode == "review_all" and threshold is None)
        or (
            mode == "threshold"
            and isinstance(threshold, (int, float))
            and not isinstance(threshold, bool)
            and 0 <= threshold <= 1
        )
    ):
        raise ValueError(f"{run_id}: invalid routing policy")

    digest = manifest.get("pipeline_sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"{run_id}: missing or invalid pipeline SHA-256")
    versions = manifest.get("software_versions")
    if (
        not isinstance(versions, dict)
        or set(versions) != {"python", *_PACKAGES}
        or not all(isinstance(value, str) and value for value in versions.values())
    ):
        raise ValueError(f"{run_id}: invalid software versions")

    checksums = manifest.get("input_checksums")
    if (
        not isinstance(checksums, dict)
        or set(checksums) != {"X_train.csv", "y_train.csv"}
        or not all(
            isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value)
            for value in checksums.values()
        )
        or manifest.get("model") not in ("MultinomialNB", "LogisticRegression")
        or not isinstance(manifest.get("model_parameters"), dict)
        or type(manifest.get("seed")) is not int
        or type(manifest.get("fold_count")) is not int
        or not 2 <= manifest["fold_count"] <= 5
    ):
        raise ValueError(f"{run_id}: invalid training metadata")
    return cast(Manifest, manifest)


def load_release(run_id: str, artifacts_dir: Path = ARTIFACTS_DIR) -> Release:
    manifest = load_manifest(run_id, artifacts_dir)
    installed = software_versions()
    mismatches = [
        f"{name} requires {expected}, installed {installed[name]}"
        for name, expected in manifest["software_versions"].items()
        if installed[name] != expected
    ]
    if mismatches:
        raise ValueError(
            f"{run_id}: incompatible environment. " + ". ".join(mismatches)
        )

    path = release_path(run_id, artifacts_dir) / "pipeline.joblib"
    payload = _artifact_bytes(path)
    if hashlib.sha256(payload).hexdigest() != manifest["pipeline_sha256"]:
        raise ValueError(f"{run_id}: pipeline SHA-256 mismatch")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            pipeline = joblib.load(io.BytesIO(payload))
    except Exception as error:
        raise ValueError(
            f"{run_id}: could not load the local fitted pipeline"
        ) from error
    if not isinstance(pipeline, Pipeline) or tuple(pipeline.named_steps) != (
        "tfidf",
        "classifier",
    ):
        raise ValueError(f"{run_id}: expected a fitted TF-IDF classification pipeline")
    if getattr(pipeline, "run_id_", None) != run_id:
        raise ValueError(f"{run_id}: pipeline run ID mismatch")

    vectorizer, classifier = pipeline["tfidf"], pipeline["classifier"]
    if not isinstance(vectorizer, TfidfVectorizer) or not getattr(
        vectorizer, "vocabulary_", None
    ):
        raise ValueError(f"{run_id}: missing fitted TF-IDF vocabulary")
    classes = tuple(str(label) for label in getattr(classifier, "classes_", ()))
    if (
        type(classifier).__name__ != manifest["model"]
        or len(classes) != len(ROUTES)
        or set(classes) != set(manifest["label_order"])
    ):
        raise ValueError(
            f"{run_id}: classifier or class labels differ from the manifest"
        )
    return Release(manifest, pipeline)
