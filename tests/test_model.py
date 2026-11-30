import csv
import json
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB

from triage import train
from triage.predict import ModelScore, score_texts
from triage.release import load_manifest, load_release
from triage.routing import ROUTES


def training_tickets() -> pd.DataFrame:
    topics = ("shared", "helpdesk", "deploy", "mail", "domain", "printer", "retire")
    return pd.DataFrame(
        [
            (f"{i}-{example}", f"{topic} {example}", label)
            for i, (label, topic) in enumerate(zip(ROUTES, topics, strict=True))
            for example in ("alpha", "beta")
        ],
        columns=["id", "text", "category_truth"],
    )


def held_out(truth: str, score: float, count: int) -> list[train.HeldOutPrediction]:
    output = ModelScore("Fileservice", {"Fileservice": score, "Software": 1 - score}, 4)
    return [
        train.HeldOutPrediction(f"{truth}-{score}-{index}", truth, 1, output)
        for index in range(count)
    ]


class TrainingTests(unittest.TestCase):
    def test_trains_on_shared_stratified_folds_and_reloads_the_same_scores(
        self,
    ) -> None:
        tickets = training_tickets()
        checksums = {"X_train.csv": "1" * 32, "y_train.csv": "2" * 32}
        with (
            TemporaryDirectory() as temporary,
            patch.object(
                train, "load_training_inputs", return_value=(tickets, checksums)
            ),
            patch.object(joblib, "dump", wraps=joblib.dump) as dump,
        ):
            artifacts = Path(temporary)
            directory = train.train_release(
                "fixture", raw_dir=artifacts, artifacts_dir=artifacts
            )
            release = load_release("fixture", artifacts)
            with (directory / "oof_predictions.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(release.manifest["fold_count"], 2)
        self.assertEqual(release.manifest["seed"], 42)
        self.assertEqual(
            release.manifest["policy"], {"mode": "review_all", "threshold": None}
        )
        self.assertEqual(len(rows), 3 * len(tickets))
        labels_by_id = dict(zip(tickets["id"], tickets["category_truth"], strict=True))
        folds_by_model = {
            name: {row["id"]: row["fold"] for row in rows if row["model"] == name}
            for name in ("DummyClassifier", "MultinomialNB", "LogisticRegression")
        }
        reference = folds_by_model["DummyClassifier"]
        self.assertEqual(set(reference), set(labels_by_id))
        self.assertEqual(folds_by_model["MultinomialNB"], reference)
        self.assertEqual(folds_by_model["LogisticRegression"], reference)
        self.assertEqual(
            Counter(
                (fold, labels_by_id[ticket_id]) for ticket_id, fold in reference.items()
            ),
            {(fold, label): 1 for fold in ("1", "2") for label in ROUTES},
        )

        assert dump.call_args is not None
        samples = ["domain alpha", "printer beta", "田田田田"]
        before = score_texts(dump.call_args.args[0], samples)
        after = score_texts(release.pipeline, samples)
        classes = tuple(str(label) for label in release.pipeline[-1].classes_)
        self.assertEqual(set(classes), set(ROUTES))
        self.assertNotEqual(classes, tuple(release.manifest["label_order"]))
        for original, loaded in zip(before, after, strict=True):
            self.assertEqual(tuple(loaded.probabilities), classes)
            self.assertEqual(loaded.classifier_label, original.classifier_label)
            self.assertEqual(loaded.known_feature_count, original.known_feature_count)
            np.testing.assert_allclose(
                list(loaded.probabilities.values()),
                list(original.probabilities.values()),
                rtol=1e-10,
                atol=1e-12,
            )
        np.testing.assert_allclose(
            [list(row.probabilities.values()) for row in after],
            release.pipeline.predict_proba(samples),
            rtol=1e-10,
            atol=1e-12,
        )
        self.assertEqual(after[-1].known_feature_count, 0)

    def test_does_not_learn_features_from_held_out_tickets(self) -> None:
        tickets = training_tickets()
        tickets["text"] = [chr(0x4E00 + index) * 5 for index in range(len(tickets))]
        even = np.arange(0, len(tickets), 2, dtype=np.intp)
        odd = np.arange(1, len(tickets), 2, dtype=np.intp)

        result = train._compare(MultinomialNB(), tickets, [(even, odd), (odd, even)])

        self.assertCountEqual(
            [row.ticket_id for row in result.predictions], tickets["id"]
        )
        self.assertEqual(
            [row.model_score.known_feature_count for row in result.predictions],
            [0] * len(tickets),
        )

    def test_stops_before_fitting_when_a_category_has_only_one_ticket(self) -> None:
        tickets = training_tickets().iloc[:-1]
        with (
            TemporaryDirectory() as temporary,
            patch.object(train, "load_training_inputs", return_value=(tickets, {})),
            patch.object(train, "_compare") as compare,
        ):
            artifacts = Path(temporary)
            with self.assertRaisesRegex(ValueError, "fewer than two.*EOL=1"):
                train.train_release(
                    "fixture", raw_dir=artifacts, artifacts_dir=artifacts
                )
            compare.assert_not_called()
            self.assertFalse((artifacts / "fixture").exists())

    def test_model_selection_uses_macro_f1_then_minimum_recall_then_naive_bayes(
        self,
    ) -> None:
        baseline = train.CandidateResult(
            [], [0.6, 0.6], 0.6, 0.0, dict.fromkeys(ROUTES, 0.3)
        )
        higher_recall = replace(
            baseline, pooled_class_recall=dict.fromkeys(ROUTES, 0.4)
        )
        for bayes, logistic, expected in (
            (replace(baseline, mean_macro_f1=0.61), higher_recall, "MultinomialNB"),
            (baseline, higher_recall, "LogisticRegression"),
            (baseline, baseline, "MultinomialNB"),
        ):
            with self.subTest(expected=expected, recall=logistic.pooled_class_recall):
                self.assertEqual(
                    train._select_model(
                        {"MultinomialNB": bayes, "LogisticRegression": logistic}
                    ),
                    expected,
                )


class CutoffSelectionTests(unittest.TestCase):
    def test_cutoff_prefers_coverage_then_breaks_ties_at_the_higher_threshold(
        self,
    ) -> None:
        rows = (
            held_out("Fileservice", 0.82, 27)
            + held_out("Software", 0.82, 3)
            + held_out("Software", 0.60, 4)
        )
        threshold, sweep = train._select_cutoff(rows)

        self.assertEqual(threshold, 0.80)
        self.assertEqual(
            [point["threshold"] for point in sweep], [step / 20 for step in range(21)]
        )
        self.assertEqual(sweep[16]["accepted"], 30)
        self.assertEqual(sweep[16]["accepted_accuracy"], 0.90)
        self.assertIs(sweep[16]["qualifies"], True)
        self.assertIs(sweep[12]["qualifies"], False)
        self.assertEqual(
            train._select_cutoff(rows + held_out("Fileservice", 0.75, 5))[0], 0.75
        )

    def test_cutoff_requires_thirty_acceptances_and_ninety_percent_accuracy(
        self,
    ) -> None:
        for rows in (
            held_out("Fileservice", 0.82, 29),
            held_out("Fileservice", 0.82, 26) + held_out("Software", 0.82, 4),
        ):
            with self.subTest(total=len(rows)):
                threshold, sweep = train._select_cutoff(rows)
                self.assertIsNone(threshold)
                self.assertFalse(any(point["qualifies"] for point in sweep))


class ReleaseVerificationTests(unittest.TestCase):
    def test_incompatible_or_modified_artifacts_are_rejected_before_loading(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary:
            artifacts = Path(temporary)
            directory = artifacts / "demo-v1"
            directory.mkdir()
            (directory / "pipeline.joblib").write_bytes(b"modified artifact")
            manifest = load_manifest("demo-v1")
            for versions, message in (
                (
                    {**manifest["software_versions"], "python": "0.0.0"},
                    "incompatible environment",
                ),
                (manifest["software_versions"], "pipeline SHA-256 mismatch"),
            ):
                with (
                    self.subTest(message=message),
                    patch.object(joblib, "load") as load,
                ):
                    (directory / "manifest.json").write_text(
                        json.dumps({**manifest, "software_versions": versions}),
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        load_release("demo-v1", artifacts)
                    load.assert_not_called()
