import argparse
import csv
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_fscore_support,
)

from triage.data import RAW_DIR, clean_text, load_csv_pair, normalize_text
from triage.predict import ModelScore, score_texts, validate_text
from triage.release import ARTIFACTS_DIR, Manifest, Release, load_release, release_path
from triage.routing import RoutingDecision, RoutingPolicy, decide_route

ORIGINAL_CASES = RAW_DIR.parents[1] / "tests" / "original_cases.csv"
_TRAIN_ROWS = 1572
_TEST_ROWS = 657
_OUTPUTS = (
    "test_audit.csv",
    "original_case_results.csv",
    "confusion_matrix.png",
    "model_report.md",
    "metrics.json",
)
_OBSERVED_COLUMNS = (
    "classifier_label",
    "classifier_probability",
    "known_feature_count",
    "predicted_label",
    "score",
    "suggested_team",
    "assigned_label",
    "assigned_team",
    "disposition",
    "review_reason",
)


@dataclass(frozen=True)
class _TestTicket:
    ticket_id: str
    truth: str
    text: str
    training_id_overlap: bool
    training_text_overlap: bool
    exclusion_reason: str | None


@dataclass(frozen=True)
class _OriginalCase:
    case_id: str
    text: str
    expected_label: str | None


@dataclass(frozen=True)
class _Observation:
    score: ModelScore
    route: RoutingDecision

    @property
    def classifier_probability(self) -> float:
        return self.score.probabilities[self.score.classifier_label]


class _ClassMetrics(TypedDict):
    precision: float
    recall: float
    f1: float
    support: int


class _ClassifierMetrics(TypedDict):
    correct: int
    accuracy: float | None
    macro_f1: float
    weighted_f1: float
    per_class: dict[str, _ClassMetrics]
    zero_support_classes: list[str]
    confusion_matrix: list[list[int]]


class _Coverage(TypedDict):
    support: int
    accepted: int
    coverage: float | None


class _PolicyMetrics(TypedDict):
    evaluated: int
    accepted: int
    correct_accepted: int
    coverage: float | None
    accepted_accuracy: float | None
    review_count: int
    review_fraction: float | None
    per_class: dict[str, _Coverage]


class _SubsetMetrics(TypedDict):
    classifier: _ClassifierMetrics
    policy_metrics: _PolicyMetrics


class _SplitAudit(TypedDict):
    official_rows: int
    evaluable_rows: int
    excluded_rows: int
    training_id_overlap: int
    training_text_overlap: int
    evaluable_training_text_overlap: int
    unseen_text_evaluable_rows: int
    exclusions: list[dict[str, str]]


class _CaseMetrics(TypedDict):
    clear_cases: int
    clear_correct: int
    clear_accuracy: float | None
    review_preferred_cases: int
    review_preferred_deferred: int
    review_preferred_auto_routed: int


class _EvaluationMetrics(TypedDict):
    run_id: str
    model: str
    pipeline_sha256: str
    label_order: list[str]
    policy: RoutingPolicy
    zero_division: int
    test_split: _SplitAudit
    official_test: _SubsetMetrics
    unseen_text: _SubsetMetrics
    original_cases: _CaseMetrics


def _training_reference(path: Path) -> tuple[set[str], set[str]]:
    audit = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"id", "normalized_text_sha256", "exclusion_reason"}
    if len(audit) != _TRAIN_ROWS or not required.issubset(audit.columns):
        raise ValueError(
            f"{path.name} must account for all {_TRAIN_ROWS} training IDs."
        )

    ids = audit["id"]
    hashes = audit["normalized_text_sha256"]
    empty = audit["exclusion_reason"].isin(["missing_description", "blank_description"])
    if (
        not ids.is_unique
        or ids.str.strip().eq("").any()
        or not hashes[empty].eq("").all()
        or not hashes[~empty].str.fullmatch(r"[0-9a-f]{64}").all()
    ):
        raise ValueError(f"{path.name} has invalid training IDs or text hashes.")
    return set(ids), set(hashes[~empty])


def _inspect_test_rows(
    tickets: pd.DataFrame, training_ids: set[str], training_hashes: set[str]
) -> list[_TestTicket]:
    inspected = []
    for ticket_id, description, truth in tickets.itertuples(index=False, name=None):
        text = clean_text(description) if isinstance(description, str) else ""
        key = normalize_text(text)
        text_matches = bool(key) and (
            hashlib.sha256(key.encode("utf-8")).hexdigest() in training_hashes
        )
        id_matches = ticket_id in training_ids
        reason = None
        if id_matches:
            reason = "Training ID overlap"
        elif not isinstance(description, str):
            reason = "Missing description"
        elif not text:
            reason = "Blank description"
        else:
            try:
                validate_text(text)
            except ValueError as error:
                reason = str(error)
        inspected.append(
            _TestTicket(ticket_id, truth, text, id_matches, text_matches, reason)
        )
    return inspected


def _load_original_cases(path: Path, labels: list[str]) -> list[_OriginalCase]:
    columns = ["case_id", "description", "expected_label", "review_preferred"]
    cases = []
    ids: set[str] = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != columns:
            raise ValueError(f"{path.name} has an unexpected header.")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name} has an incomplete original case.")
            case_id, text, label, prefer_review = (row[name] for name in columns)
            if not case_id.strip() or case_id in ids:
                raise ValueError(f"{path.name} requires nonempty, unique case IDs.")
            if (not label and prefer_review != "true") or (
                label and (label not in labels or prefer_review != "false")
            ):
                raise ValueError(f"{case_id} has an invalid expected outcome.")
            try:
                cleaned = validate_text(text)
            except ValueError as error:
                raise ValueError(
                    f"{case_id} has an invalid description. {error}"
                ) from error
            ids.add(case_id)
            cases.append(_OriginalCase(case_id, cleaned, label or None))

    clear = Counter(
        case.expected_label for case in cases if case.expected_label is not None
    )
    ambiguous = sum(case.expected_label is None for case in cases)
    if clear != dict.fromkeys(labels, 5) or ambiguous != 7:
        raise ValueError(
            f"{path.name} requires five clear cases per label and seven review cases."
        )
    return cases


def _observe(release: Release, texts: Sequence[str]) -> list[_Observation]:
    manifest = release.manifest
    return [
        _Observation(
            score,
            decide_route(
                score.probabilities,
                score.known_feature_count,
                manifest["policy"]["threshold"],
                manifest["routing_map"],
            ),
        )
        for score in score_texts(release.pipeline, texts)
    ]


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _summarize(
    rows: list[tuple[str, _Observation]], labels: list[str]
) -> _SubsetMetrics:
    actual = [truth for truth, _ in rows]
    predicted = [item.score.classifier_label for _, item in rows]
    if actual:
        matrix = [
            [int(count) for count in row]
            for row in confusion_matrix(actual, predicted, labels=labels)
        ]
        precision, recall, f1, support = precision_recall_fscore_support(
            actual, predicted, labels=labels, zero_division=0
        )
    else:
        matrix = [[0] * len(labels) for _ in labels]
        precision = recall = f1 = [0.0] * len(labels)
        support = [0] * len(labels)
    per_class: dict[str, _ClassMetrics] = {
        label: {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(n),
        }
        for label, p, r, f, n in zip(
            labels, precision, recall, f1, support, strict=True
        )
    }
    correct = sum(matrix[i][i] for i in range(len(labels)))
    accepted_by_class: Counter[str] = Counter()
    correct_accepted = 0
    for truth, item in rows:
        if item.route.status == "auto_routed":
            accepted_by_class[truth] += 1
            correct_accepted += int(item.route.assigned_label == truth)
    evaluated = len(rows)
    accepted = sum(accepted_by_class.values())
    reviewed = evaluated - accepted
    return {
        "classifier": {
            "correct": correct,
            "accuracy": _fraction(correct, evaluated),
            "macro_f1": mean(item["f1"] for item in per_class.values()),
            "weighted_f1": (
                sum(item["f1"] * item["support"] for item in per_class.values())
                / evaluated
                if evaluated
                else 0.0
            ),
            "per_class": per_class,
            "zero_support_classes": [
                label for label in labels if not per_class[label]["support"]
            ],
            "confusion_matrix": matrix,
        },
        "policy_metrics": {
            "evaluated": evaluated,
            "accepted": accepted,
            "correct_accepted": correct_accepted,
            "coverage": _fraction(accepted, evaluated),
            "accepted_accuracy": _fraction(correct_accepted, accepted),
            "review_count": reviewed,
            "review_fraction": _fraction(reviewed, evaluated),
            "per_class": {
                label: {
                    "support": per_class[label]["support"],
                    "accepted": accepted_by_class[label],
                    "coverage": _fraction(
                        accepted_by_class[label], per_class[label]["support"]
                    ),
                }
                for label in labels
            },
        },
    }


def _split_audit(tickets: list[_TestTicket]) -> _SplitAudit:
    exclusions = [
        {"id": ticket.ticket_id, "reason": ticket.exclusion_reason}
        for ticket in tickets
        if ticket.exclusion_reason is not None
    ]
    evaluable = len(tickets) - len(exclusions)
    seen_evaluable = sum(
        ticket.training_text_overlap
        for ticket in tickets
        if ticket.exclusion_reason is None
    )
    return {
        "official_rows": len(tickets),
        "evaluable_rows": evaluable,
        "excluded_rows": len(exclusions),
        "training_id_overlap": sum(ticket.training_id_overlap for ticket in tickets),
        "training_text_overlap": sum(
            ticket.training_text_overlap for ticket in tickets
        ),
        "evaluable_training_text_overlap": seen_evaluable,
        "unseen_text_evaluable_rows": evaluable - seen_evaluable,
        "exclusions": exclusions,
    }


def _summarize_cases(
    cases: list[_OriginalCase], observations: list[_Observation]
) -> _CaseMetrics:
    clear_total = clear_correct = ambiguous_total = ambiguous_deferred = 0
    for case, item in zip(cases, observations, strict=True):
        if case.expected_label is None:
            ambiguous_total += 1
            ambiguous_deferred += int(item.route.status == "needs_review")
        else:
            clear_total += 1
            clear_correct += int(case.expected_label == item.score.classifier_label)
    return {
        "clear_cases": clear_total,
        "clear_correct": clear_correct,
        "clear_accuracy": _fraction(clear_correct, clear_total),
        "review_preferred_cases": ambiguous_total,
        "review_preferred_deferred": ambiguous_deferred,
        "review_preferred_auto_routed": ambiguous_total - ambiguous_deferred,
    }


def _observed_fields(item: _Observation) -> dict[str, object]:
    route = item.route
    return {
        "classifier_label": item.score.classifier_label,
        "classifier_probability": item.classifier_probability,
        "known_feature_count": item.score.known_feature_count,
        "predicted_label": route.predicted_label,
        "score": route.score,
        "suggested_team": route.suggested_team,
        "assigned_label": route.assigned_label,
        "assigned_team": route.assigned_team,
        "disposition": route.status,
        "review_reason": route.review_reason,
    }


def _write_csv(
    path: Path, columns: Sequence[str], rows: Iterable[dict[str, object]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_test_audit(
    path: Path, tickets: list[_TestTicket], observations: dict[str, _Observation]
) -> None:
    columns = (
        "id",
        "category_truth",
        "training_id_overlap",
        "training_text_overlap",
        "evaluable",
        "exclusion_reason",
        *_OBSERVED_COLUMNS,
    )
    rows = []
    for ticket in tickets:
        item = observations.get(ticket.ticket_id)
        rows.append(
            {
                "id": ticket.ticket_id,
                "category_truth": ticket.truth,
                "training_id_overlap": ticket.training_id_overlap,
                "training_text_overlap": ticket.training_text_overlap,
                "evaluable": item is not None,
                "exclusion_reason": ticket.exclusion_reason,
                **(
                    _observed_fields(item)
                    if item is not None
                    else {"disposition": "excluded"}
                ),
            }
        )
    _write_csv(path, columns, rows)


def _write_confusion_matrix(path: Path, metrics: _EvaluationMetrics) -> None:
    official = metrics["official_test"]
    evaluated = official["policy_metrics"]["evaluated"]
    figure = Figure(figsize=(9.2, 7.1), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    display = ConfusionMatrixDisplay(
        np.asarray(official["classifier"]["confusion_matrix"], dtype=int),
        display_labels=metrics["label_order"],
    )
    display.plot(
        ax=axis, cmap="Blues", colorbar=False, xticks_rotation=35, values_format="d"
    )
    axis.set(
        title=f"{metrics['run_id']} · Official test (n={evaluated})",
        xlabel="Predicted category",
        ylabel="Actual category",
    )
    figure.savefig(path, dpi=150)


def _percent(rate: float | None) -> str:
    return "Not applicable" if rate is None else f"{rate:.2%}"


def _validation_report(directory: Path, manifest: Manifest) -> list[str]:
    source = directory / "validation.json"
    stored = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(stored, dict) or any(
        stored.get(field) != expected
        for field, expected in (
            ("run_id", manifest["run_id"]),
            ("selected_model", manifest["model"]),
            ("label_order", manifest["label_order"]),
            ("fold_count", manifest["fold_count"]),
            ("policy", manifest["policy"]),
        )
    ):
        raise ValueError(f"{source.name} does not match the frozen release.")
    try:
        results = stored["policy_metrics"]
        lines = [
            "## Training validation",
            "",
            f"Compared {stored['training_rows']} training tickets over "
            f"{manifest['fold_count']} stratified folds with seed {manifest['seed']}.",
            "",
            "| Candidate | Mean macro F1 | Fold standard deviation | Selection |",
            "|---|---:|---:|---|",
        ]
        for name, model in stored["candidates"].items():
            selection = "Selected" if model["selected"] else "Comparison"
            lines.append(
                f"| {name} | {model['mean_macro_f1']:.4f} "
                f"| {model['std_macro_f1']:.4f} | {selection} |"
            )
        threshold = manifest["policy"]["threshold"]
        frozen = "Review all" if threshold is None else f"Cutoff {threshold:.2f}"
        lines.extend(
            [
                "",
                f"**Frozen policy** · {frozen}. Validation auto-routed "
                f"{results['accepted']}/{results['evaluated']} tickets, with "
                f"{results['correct_accepted']} correct assignments "
                f"({_percent(results['accepted_accuracy'])} accepted accuracy).",
                "",
                "The full comparison, cutoff sweep and validation errors are retained. "
                "[Validation results](validation.json)",
            ]
        )
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError(f"{source.name} has incomplete validation results.") from error
    return lines


def _highest_error(rows: Iterable[tuple[str, str, _Observation]], group: str) -> str:
    mistake = max(
        (row for row in rows if row[1] != row[2].score.classifier_label),
        key=lambda row: (
            row[2].route.status == "auto_routed",
            row[2].classifier_probability,
        ),
        default=None,
    )
    if mistake is None:
        return f"The classifier made zero errors in the {group}."
    row_id, truth, item = mistake
    team = item.route.assigned_team
    disposition = (
        f"It was assigned to {team}." if team else "It was deferred for review."
    )
    return (
        f"In the {group}, `{row_id}` had source label {truth} and was classified as "
        f"{item.score.classifier_label} at {_percent(item.classifier_probability)}. "
        f"{disposition}"
    )


def _write_report(
    path: Path, metrics: _EvaluationMetrics, validation: list[str], errors: list[str]
) -> None:
    split = metrics["test_split"]
    cases = metrics["original_cases"]
    lines = [
        f"# Triage evaluation for {metrics['run_id']}",
        "",
        f"Frozen classifier {metrics['model']}. "
        "[Manifest](manifest.json) · [Machine-readable metrics](metrics.json)",
        "",
        *validation,
        "",
        "## Official test and unseen text",
        "",
        f"The official split contained {split['official_rows']} IDs. "
        f"{split['evaluable_rows']} were evaluable and "
        f"{split['excluded_rows']} were excluded. "
        f"Training overlap affected {split['training_id_overlap']} IDs and "
        f"{split['training_text_overlap']} normalized descriptions.",
        "",
        f"The unseen subset contains {split['unseen_text_evaluable_rows']} "
        "evaluable tickets "
        "whose normalized text is absent from all nonblank training descriptions, "
        "including text quarantined for conflicting labels. "
        "[Row-level audit](test_audit.csv) · [Data provenance](../../data/README.md)",
    ]
    if split["exclusions"]:
        lines.extend(["", "Excluded tickets", ""])
        lines.extend(
            f"- `{entry['id']}` · {entry['reason']}" for entry in split["exclusions"]
        )
    subsets = [
        ("Official test", metrics["official_test"]),
        ("Unseen text", metrics["unseen_text"]),
    ]
    lines.extend(
        [
            "",
            "| Split | Evaluated | Accuracy | Macro F1 | Weighted F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, subset in subsets:
        classifier, policy = subset["classifier"], subset["policy_metrics"]
        lines.append(
            f"| {name} | {policy['evaluated']} | {_percent(classifier['accuracy'])} "
            f"| {classifier['macro_f1']:.4f} | {classifier['weighted_f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Classifier results include every evaluable row. "
            "Undefined class precision, recall and F1 are reported as zero. "
            "Macro F1 weights all seven labels equally.",
            "",
            "![Test confusion matrix, actual by predicted](confusion_matrix.png)",
            "",
            "## Review workload",
            "",
            "| Split | Auto-routed | Coverage | Correct assignments | "
            "Accepted accuracy | Review |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, subset in subsets:
        policy = subset["policy_metrics"]
        lines.append(
            f"| {name} | {policy['accepted']} | {_percent(policy['coverage'])} "
            f"| {policy['correct_accepted']} | {_percent(policy['accepted_accuracy'])} "
            f"| {policy['review_count']} ({_percent(policy['review_fraction'])}) |"
        )
    for name, subset in subsets:
        classifier, policy = subset["classifier"], subset["policy_metrics"]
        zero_support = ", ".join(classifier["zero_support_classes"]) or "None"
        lines.extend(
            [
                "",
                f"### {name} by true class",
                "",
                f"**Zero-support classes** · {zero_support}.",
                "",
                "| Class | Support | Precision | Recall | F1 | Accepted | Coverage |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label in metrics["label_order"]:
            item, coverage = classifier["per_class"][label], policy["per_class"][label]
            lines.append(
                f"| {label} | {item['support']} | {item['precision']:.4f} "
                f"| {item['recall']:.4f} | {item['f1']:.4f} | {coverage['accepted']} "
                f"| {_percent(coverage['coverage'])} |"
            )
    lines.extend(
        [
            "",
            "## Independent fictional cases",
            "",
            f"Clear-case classifier accuracy was {cases['clear_correct']}/"
            f"{cases['clear_cases']} "
            f"({_percent(cases['clear_accuracy'])}). "
            f"{cases['review_preferred_deferred']}/{cases['review_preferred_cases']} "
            "review-preferred cases were deferred. "
            "[Observed case results](original_case_results.csv) · "
            "[Fixed expectations](../../tests/original_cases.csv)",
            "",
            "## Observed errors and limitations",
            "",
            *errors,
            "",
            "The training set contained only two distinct EOL descriptions. "
            "The validation target applies to aggregate routing on the training folds. "
            "Similar templates can persist after exact-match filtering. "
            "This dataset represents one service desk.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _evaluate_to(
    stage: Path,
    directory: Path,
    release: Release,
    raw_dir: Path,
    cases_path: Path,
) -> None:
    manifest = release.manifest
    labels = manifest["label_order"]
    validation = _validation_report(directory, manifest)
    training_ids, training_hashes = _training_reference(
        directory / "training_audit.csv"
    )
    cases = _load_original_cases(cases_path, labels)
    test = load_csv_pair(
        raw_dir / "X_test.csv", raw_dir / "y_test.csv", expected_rows=_TEST_ROWS
    )
    tickets = _inspect_test_rows(test, training_ids, training_hashes)
    eligible = [ticket for ticket in tickets if ticket.exclusion_reason is None]
    official = dict(
        zip(
            (ticket.ticket_id for ticket in eligible),
            _observe(release, [ticket.text for ticket in eligible]),
            strict=True,
        )
    )
    original = _observe(release, [case.text for case in cases])
    metrics: _EvaluationMetrics = {
        "run_id": manifest["run_id"],
        "model": manifest["model"],
        "pipeline_sha256": manifest["pipeline_sha256"],
        "label_order": labels,
        "policy": manifest["policy"],
        "zero_division": 0,
        "test_split": _split_audit(tickets),
        "official_test": _summarize(
            [(ticket.truth, official[ticket.ticket_id]) for ticket in eligible], labels
        ),
        "unseen_text": _summarize(
            [
                (ticket.truth, official[ticket.ticket_id])
                for ticket in eligible
                if not ticket.training_text_overlap
            ],
            labels,
        ),
        "original_cases": _summarize_cases(cases, original),
    }
    errors = [
        _highest_error(
            (
                (ticket.ticket_id, ticket.truth, official[ticket.ticket_id])
                for ticket in eligible
            ),
            "official test",
        ),
        "",
        _highest_error(
            (
                (case.case_id, case.expected_label, item)
                for case, item in zip(cases, original, strict=True)
                if case.expected_label is not None
            ),
            "clear fictional cases",
        ),
    ]
    _write_test_audit(stage / "test_audit.csv", tickets, official)
    _write_csv(
        stage / "original_case_results.csv",
        ("case_id", *_OBSERVED_COLUMNS),
        (
            {"case_id": case.case_id, **_observed_fields(item)}
            for case, item in zip(cases, original, strict=True)
        ),
    )
    _write_confusion_matrix(stage / "confusion_matrix.png", metrics)
    _write_report(stage / "model_report.md", metrics, validation, errors)
    (stage / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def evaluate_release(
    run_id: str,
    raw_dir: Path = RAW_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    cases_path: Path = ORIGINAL_CASES,
) -> Path:
    directory = release_path(run_id, artifacts_dir)
    lock = directory / ".evaluation-pending"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise FileExistsError(f"{run_id} already has a pending evaluation.") from error
    try:
        if any(
            (directory / name).exists() or (directory / name).is_symlink()
            for name in _OUTPUTS
        ):
            raise FileExistsError(f"{run_id} already has evaluation artifacts.")
        frozen = load_release(run_id, artifacts_dir)
        with TemporaryDirectory(dir=lock) as temporary:
            stage = Path(temporary)
            _evaluate_to(stage, directory, frozen, raw_dir, cases_path)
            published = []
            try:
                for name in _OUTPUTS:
                    target = directory / name
                    target.hardlink_to(stage / name)
                    published.append(target)
            except BaseException:
                for target in reversed(published):
                    target.unlink(missing_ok=True)
                raise
    finally:
        lock.rmdir()
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a frozen local Triage run.")
    parser.add_argument("--run-id", required=True)
    arguments = parser.parse_args()
    try:
        directory = evaluate_release(arguments.run_id)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Evaluation saved to {directory}")


if __name__ == "__main__":
    main()
