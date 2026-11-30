from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.pipeline import Pipeline

from triage.data import clean_text
from triage.release import Release
from triage.routing import RoutingDecision, decide_route


@dataclass(frozen=True)
class ModelScore:
    classifier_label: str
    probabilities: dict[str, float]
    known_feature_count: int


def score_texts(pipeline: Pipeline, texts: Sequence[str]) -> list[ModelScore]:
    if len(texts) == 0:
        return []
    features = pipeline[:-1].transform(texts).tocsr()
    classifier = pipeline[-1]
    labels = tuple(str(label) for label in classifier.classes_)
    predictions = classifier.predict(features)
    probabilities = classifier.predict_proba(features)
    feature_counts = np.diff(features.indptr)
    return [
        ModelScore(
            str(prediction), dict(zip(labels, map(float, row), strict=True)), int(count)
        )
        for prediction, row, count in zip(
            predictions, probabilities, feature_counts, strict=True
        )
    ]


def validate_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Enter a ticket description as plain text.")
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Enter a ticket description.")
    if len(cleaned) > 5000:
        raise ValueError("Enter a ticket description of at most 5,000 characters.")
    if not any(character.isalpha() or character.isdigit() for character in cleaned):
        raise ValueError("Include at least one letter or digit in the description.")
    return cleaned


def predict_ticket(release: Release, text: str) -> RoutingDecision:
    score = score_texts(release.pipeline, [validate_text(text)])[0]
    return decide_route(
        score.probabilities,
        score.known_feature_count,
        release.manifest["policy"]["threshold"],
        release.manifest["routing_map"],
    )
