import argparse
import csv
import hashlib
import json
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory
from typing import TypedDict

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from triage.data import (
    RAW_DIR,
    load_training_inputs,
    prepare_training_data,
    require_training_support,
    vectorizer_text,
)
from triage.predict import ModelScore, score_texts
from triage.release import (
    ARTIFACTS_DIR,
    Manifest,
    load_release,
    release_path,
    software_versions,
)
from triage.routing import ROUTES, RoutingPolicy, decide_route

SEED = 42
_TFIDF = {"analyzer": "char_wb", "ngram_range": (3, 5), "lowercase": True, "min_df": 1}

type Estimator = DummyClassifier | MultinomialNB | LogisticRegression
type Fold = tuple[NDArray[np.intp], NDArray[np.intp]]


@dataclass(frozen=True)
class HeldOutPrediction:
    ticket_id: str
    truth: str
    fold: int
    model_score: ModelScore


@dataclass(frozen=True)
class CandidateResult:
    predictions: list[HeldOutPrediction]
    fold_macro_f1: list[float]
    mean_macro_f1: float
    std_macro_f1: float
    pooled_class_recall: dict[str, float]


class PolicyMetrics(TypedDict):
    evaluated: int
    accepted: int
    correct_accepted: int
    coverage: float | None
    accepted_accuracy: float | None
    review_count: int
    review_fraction: float | None
    per_class: dict[str, dict[str, int | float | None]]


def _fit(estimator: Estimator, tickets: pd.DataFrame) -> Pipeline:
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(**_TFIDF, preprocessor=vectorizer_text)),
            ("classifier", clone(estimator)),
        ]
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(tickets["text"].tolist(), tickets["category_truth"].tolist())
    except ConvergenceWarning as error:
        raise ValueError(
            f"{type(estimator).__name__} failed to converge: {error}"
        ) from error
    return pipeline


def _compare(
    estimator: Estimator, tickets: pd.DataFrame, folds: list[Fold]
) -> CandidateResult:
    predictions: list[HeldOutPrediction] = []
    fold_scores = []
    for fold, (train_indices, held_out_indices) in enumerate(folds, start=1):
        model = _fit(estimator, tickets.iloc[train_indices])
        held_out = tickets.iloc[held_out_indices]
        truth = held_out["category_truth"].tolist()
        scores = score_texts(model, held_out["text"].tolist())
        predicted = [score.classifier_label for score in scores]
        fold_scores.append(
            float(
                f1_score(
                    truth,
                    predicted,
                    labels=list(ROUTES),
                    average="macro",
                    zero_division=0,
                )
            )
        )
        predictions.extend(
            HeldOutPrediction(ticket_id, label, fold, score)
            for ticket_id, label, score in zip(
                held_out["id"], truth, scores, strict=True
            )
        )
    recall = recall_score(
        [row.truth for row in predictions],
        [row.model_score.classifier_label for row in predictions],
        labels=list(ROUTES),
        average=None,
        zero_division=0,
    )
    return CandidateResult(
        predictions,
        fold_scores,
        mean(fold_scores),
        pstdev(fold_scores),
        dict(zip(ROUTES, map(float, recall), strict=True)),
    )


def _select_model(results: dict[str, CandidateResult]) -> str:
    def rank(model: str) -> tuple[float, float]:
        result = results[model]
        return result.mean_macro_f1, min(result.pooled_class_recall.values())

    return max(("MultinomialNB", "LogisticRegression"), key=rank)


def _policy_metrics(
    predictions: list[HeldOutPrediction], threshold: float | None
) -> PolicyMetrics:
    support = Counter(row.truth for row in predictions)
    accepted: Counter[str] = Counter()
    correct = 0
    for row in predictions:
        score = row.model_score
        route = decide_route(score.probabilities, score.known_feature_count, threshold)
        if route.status == "auto_routed":
            accepted[row.truth] += 1
            correct += int(route.assigned_label == row.truth)

    total = len(predictions)
    accepted_total = sum(accepted.values())
    review_count = total - accepted_total
    return {
        "evaluated": total,
        "accepted": accepted_total,
        "correct_accepted": correct,
        "coverage": accepted_total / total if total else None,
        "accepted_accuracy": correct / accepted_total if accepted_total else None,
        "review_count": review_count,
        "review_fraction": review_count / total if total else None,
        "per_class": {
            label: {
                "support": support[label],
                "accepted": accepted[label],
                "coverage": accepted[label] / support[label]
                if support[label]
                else None,
            }
            for label in ROUTES
        },
    }


def _select_cutoff(
    predictions: list[HeldOutPrediction],
) -> tuple[float | None, list[dict[str, object]]]:
    best_threshold = None
    best_count = 0
    sweep: list[dict[str, object]] = []
    for step in range(21):
        threshold = step / 20
        metrics = _policy_metrics(predictions, threshold)
        accepted = metrics["accepted"]
        qualifies = accepted >= 30 and 10 * metrics["correct_accepted"] >= 9 * accepted
        if qualifies and accepted >= best_count:
            best_threshold, best_count = threshold, accepted
        sweep.append({"threshold": threshold, "qualifies": qualifies, **metrics})
    return best_threshold, sweep


def _parameters(estimator: Estimator) -> dict[str, object]:
    return {
        "tfidf": {
            **_TFIDF,
            "preprocessor": f"{vectorizer_text.__module__}.{vectorizer_text.__name__}",
        },
        "classifier": {
            name: value
            for name, value in estimator.get_params(deep=False).items()
            if name not in ("penalty", "n_jobs")
        },
    }


def _error_analysis(
    predictions: list[HeldOutPrediction], descriptions: dict[str, str]
) -> dict[str, object]:
    errors = [
        row for row in predictions if row.truth != row.model_score.classifier_label
    ]
    confusions = Counter(
        (row.truth, row.model_score.classifier_label) for row in errors
    )
    errors.sort(
        key=lambda row: row.model_score.probabilities[row.model_score.classifier_label],
        reverse=True,
    )
    examples = []
    for row in errors:
        score = row.model_score
        examples.append(
            {
                "id": row.ticket_id,
                "fold": row.fold,
                "actual": row.truth,
                "predicted": score.classifier_label,
                "probability": score.probabilities[score.classifier_label],
                "known_feature_count": score.known_feature_count,
                "has_non_ascii_letters": any(
                    character.isalpha() and not character.isascii()
                    for character in descriptions[row.ticket_id]
                ),
            }
        )
    return {
        "misclassified": len(errors),
        "leading_confusions": [
            {"actual": actual, "predicted": predicted, "count": count}
            for (actual, predicted), count in confusions.most_common(10)
        ],
        "highest_probability_errors": examples[:10],
        "eol_errors": [row for row in examples if row["actual"] == "EOL"],
        "highest_probability_errors_with_non_ascii_letters": [
            row for row in examples if row["has_non_ascii_letters"]
        ][:10],
        "text_screen": "The non-ASCII letter screen is an aid for multilingual review.",
    }


def _write_predictions(directory: Path, results: dict[str, CandidateResult]) -> None:
    columns = [
        "model",
        "id",
        "fold",
        "category_truth",
        "predicted_label",
        "known_feature_count",
    ]
    with (directory / "oof_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, [*columns, *(f"probability_{label}" for label in ROUTES)]
        )
        writer.writeheader()
        for name, result in results.items():
            for row in result.predictions:
                score = row.model_score
                writer.writerow(
                    {
                        "model": name,
                        "id": row.ticket_id,
                        "fold": row.fold,
                        "category_truth": row.truth,
                        "predicted_label": score.classifier_label,
                        "known_feature_count": score.known_feature_count,
                        **{
                            f"probability_{label}": score.probabilities[label]
                            for label in ROUTES
                        },
                    }
                )


def _write_json(path: Path, contents: object) -> None:
    path.write_text(
        json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def train_release(
    run_id: str, raw_dir: Path = RAW_DIR, artifacts_dir: Path = ARTIFACTS_DIR
) -> Path:
    destination = release_path(run_id, artifacts_dir)
    if destination.exists():
        raise FileExistsError(f"{run_id} already exists. Choose a fresh run ID.")

    raw, checksums = load_training_inputs(raw_dir)
    training, audit = prepare_training_data(raw)
    require_training_support(training)
    fold_count = min(5, int(training["category_truth"].value_counts().min()))
    splitter = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=SEED)
    folds = list(splitter.split(training["text"], training["category_truth"]))

    estimators: dict[str, Estimator] = {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "MultinomialNB": MultinomialNB(alpha=1.0),
        "LogisticRegression": LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000),
    }
    results = {
        name: _compare(estimator, training, folds)
        for name, estimator in estimators.items()
    }
    winner = _select_model(results)
    selected = results[winner]
    beats_baseline = selected.mean_macro_f1 > results["DummyClassifier"].mean_macro_f1
    cutoff, sweep = _select_cutoff(selected.predictions)
    threshold = cutoff if beats_baseline else None
    policy: RoutingPolicy = {
        "mode": "threshold" if threshold is not None else "review_all",
        "threshold": threshold,
    }

    if not beats_baseline:
        policy_reason = "learned_model_did_not_beat_dummy"
    elif cutoff is None:
        policy_reason = "no_cutoff_met_validation_target"
    else:
        policy_reason = "validation_target_met"

    pipeline = _fit(estimators[winner], training)
    pipeline.run_id_ = run_id
    validation = {
        "run_id": run_id,
        "seed": SEED,
        "fold_count": fold_count,
        "label_order": list(ROUTES),
        "training_rows": len(training),
        "candidates": {
            name: {
                "model_parameters": _parameters(estimators[name]),
                "fold_macro_f1": result.fold_macro_f1,
                "mean_macro_f1": result.mean_macro_f1,
                "std_macro_f1": result.std_macro_f1,
                "pooled_class_recall": result.pooled_class_recall,
                "minimum_class_recall": min(result.pooled_class_recall.values()),
                "selected": name == winner,
            }
            for name, result in results.items()
        },
        "selected_model": winner,
        "model_selection_order": [
            "mean_macro_f1",
            "minimum_class_recall",
            "MultinomialNB",
        ],
        "beats_baseline": beats_baseline,
        "minimum_accepted_accuracy": 0.9,
        "minimum_accepted": 30,
        "policy_reason": policy_reason,
        "policy": policy,
        "policy_metrics": _policy_metrics(selected.predictions, threshold),
        "threshold_sweep": sweep,
        "error_analysis": _error_analysis(
            selected.predictions,
            dict(zip(training["id"], training["text"], strict=True)),
        ),
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".training-", dir=artifacts_dir) as staging:
        stage_root = Path(staging)
        stage = stage_root / run_id
        stage.mkdir()
        pipeline_file = stage / "pipeline.joblib"
        joblib.dump(pipeline, pipeline_file, compress=3)
        manifest: Manifest = {
            "run_id": run_id,
            "model": winner,
            "model_parameters": _parameters(estimators[winner]),
            "pipeline_sha256": hashlib.sha256(pipeline_file.read_bytes()).hexdigest(),
            "seed": SEED,
            "fold_count": fold_count,
            "input_checksums": checksums,
            "software_versions": software_versions(),
            "label_order": list(ROUTES),
            "routing_map": ROUTES,
            "policy": policy,
        }
        _write_json(stage / "manifest.json", manifest)
        _write_json(stage / "validation.json", validation)
        audit.to_csv(stage / "training_audit.csv", index=False, encoding="utf-8")
        _write_predictions(stage, results)
        load_release(run_id, stage_root)
        if destination.exists():
            raise FileExistsError(f"{run_id} already exists. Choose a fresh run ID.")
        stage.rename(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and freeze a local Triage run.")
    parser.add_argument("--run-id", required=True)
    arguments = parser.parse_args()
    try:
        directory = train_release(arguments.run_id)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Frozen release saved to {directory}")


if __name__ == "__main__":
    main()
