import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from PIL import Image

from triage import evaluate
from triage.predict import ModelScore
from triage.release import ARTIFACTS_DIR, load_manifest
from triage.routing import ROUTES, decide_route

FROZEN = ARTIFACTS_DIR / "demo-v1"


class EvaluationLogicTests(unittest.TestCase):
    def test_unseen_text_excludes_normalized_matches_even_if_quarantined(self) -> None:
        with TemporaryDirectory() as temporary:
            audit = Path(temporary) / "training_audit.csv"
            retained = hashlib.sha256("café acesso".encode()).hexdigest()
            quarantined = hashlib.sha256(b"shared folder").hexdigest()
            audit.write_text(
                "id,normalized_text_sha256,exclusion_reason\n"
                f"retained,{retained},\n"
                f"quarantined,{quarantined},conflicting_labels\n"
                "unused,,blank_description\n",
                encoding="utf-8",
            )
            with patch.object(evaluate, "_TRAIN_ROWS", 3):
                training_ids, hashes = evaluate._training_reference(audit)

        tickets = pd.DataFrame(
            [
                ("retained", "Café acesso", "Fileservice"),
                ("seen", "CAFE\u0301\tAcesso ", "Software"),
                ("seen-conflict", " Shared FOLDER ", "Fileservice"),
                ("unseen", "A new request", "O365"),
                ("missing", None, "O365"),
                ("blank", " \n ", "O365"),
                ("invalid", "?!", "O365"),
            ],
            columns=["id", "text", "category_truth"],
        )
        inspected = evaluate._inspect_test_rows(tickets, training_ids, hashes)
        split = evaluate._split_audit(inspected)

        self.assertEqual(split["official_rows"], 7)
        self.assertEqual(split["training_id_overlap"], 1)
        self.assertEqual(split["training_text_overlap"], 3)
        self.assertEqual(split["evaluable_rows"], 3)
        self.assertEqual(split["evaluable_training_text_overlap"], 2)
        self.assertEqual(split["unseen_text_evaluable_rows"], 1)
        self.assertEqual(split["excluded_rows"], 4)
        invalid_reason = "Include at least one letter or digit in the description."
        self.assertEqual(
            split["exclusions"],
            [
                {"id": "retained", "reason": "Training ID overlap"},
                {"id": "missing", "reason": "Missing description"},
                {"id": "blank", "reason": "Blank description"},
                {"id": "invalid", "reason": invalid_reason},
            ],
        )

    def test_matrix_keeps_deferred_predictions_and_uses_true_category_rows(
        self,
    ) -> None:
        labels = list(ROUTES)
        confident = ModelScore("Fileservice", {"Fileservice": 0.8, "Software": 0.2}, 2)
        weak = ModelScore(
            "Software", {"Software": 0.45, "Fileservice": 0.35, "O365": 0.20}, 2
        )
        accepted = evaluate._Observation(
            confident, decide_route(confident.probabilities, 2, 0.5)
        )
        deferred = evaluate._Observation(weak, decide_route(weak.probabilities, 2, 0.5))

        summary = evaluate._summarize(
            [("Fileservice", accepted), ("Fileservice", deferred), ("O365", accepted)],
            labels,
        )

        classifier, policy = summary["classifier"], summary["policy_metrics"]
        counts = classifier["confusion_matrix"]
        self.assertEqual(list(classifier["per_class"]), labels)
        self.assertEqual(
            counts[labels.index("Fileservice")][labels.index("Software")], 1
        )
        self.assertEqual(
            counts[labels.index("Software")][labels.index("Fileservice")], 0
        )
        self.assertEqual(sum(map(sum, counts)), 3)
        self.assertEqual(classifier["accuracy"], 1 / 3)
        self.assertEqual(policy["accepted"] + policy["review_count"], 3)
        self.assertEqual(policy["accepted_accuracy"], 0.5)
        self.assertEqual(policy["coverage"], 2 / 3)
        self.assertEqual(policy["per_class"]["Fileservice"]["coverage"], 0.5)
        self.assertEqual(policy["per_class"]["O365"]["coverage"], 1.0)
        self.assertIsNone(policy["per_class"]["EOL"]["coverage"])
        self.assertIn("EOL", classifier["zero_support_classes"])

    def test_empty_and_all_review_subsets_have_undefined_accepted_accuracy(
        self,
    ) -> None:
        labels = list(ROUTES)
        empty = evaluate._summarize([], labels)
        self.assertEqual(
            empty["classifier"]["confusion_matrix"], [[0] * 7 for _ in labels]
        )
        self.assertEqual(empty["classifier"]["zero_support_classes"], labels)
        self.assertIsNone(empty["classifier"]["accuracy"])
        self.assertIsNone(empty["policy_metrics"]["coverage"])
        self.assertIsNone(empty["policy_metrics"]["accepted_accuracy"])

        score = ModelScore("Fileservice", {"Fileservice": 1.0}, 4)
        item = evaluate._Observation(score, decide_route(score.probabilities, 4, None))
        all_review = evaluate._summarize([("Fileservice", item)], labels)
        self.assertEqual(all_review["classifier"]["accuracy"], 1.0)
        self.assertEqual(all_review["policy_metrics"]["coverage"], 0.0)
        self.assertEqual(all_review["policy_metrics"]["review_count"], 1)
        self.assertIsNone(all_review["policy_metrics"]["accepted_accuracy"])


class PublishedEvaluationTests(unittest.TestCase):
    def test_frozen_metrics_reconcile_with_the_row_level_audit_for_both_splits(
        self,
    ) -> None:
        manifest = load_manifest("demo-v1")
        metrics: evaluate._EvaluationMetrics = json.loads(
            (FROZEN / "metrics.json").read_text(encoding="utf-8")
        )
        with (FROZEN / "test_audit.csv").open(encoding="utf-8", newline="") as file:
            audit = list(csv.DictReader(file))
        labels = manifest["label_order"]
        self.assertEqual(labels, list(ROUTES))
        self.assertEqual(metrics["label_order"], labels)
        self.assertEqual(metrics["run_id"], manifest["run_id"])
        self.assertEqual(metrics["model"], manifest["model"])
        self.assertEqual(metrics["pipeline_sha256"], manifest["pipeline_sha256"])
        self.assertEqual(metrics["policy"], manifest["policy"])
        self.assertEqual(metrics["zero_division"], 0)

        split = metrics["test_split"]
        eligible = [row for row in audit if row["evaluable"] == "True"]
        unseen = [row for row in eligible if row["training_text_overlap"] == "False"]
        self.assertEqual(len(audit), 657)
        self.assertEqual(len({row["id"] for row in audit}), len(audit))
        self.assertEqual(split["official_rows"], len(audit))
        self.assertEqual(split["excluded_rows"], len(audit) - len(eligible))
        self.assertEqual(
            split["evaluable_training_text_overlap"], len(eligible) - len(unseen)
        )
        for subset, rows, denominator in (
            (metrics["official_test"], eligible, split["evaluable_rows"]),
            (metrics["unseen_text"], unseen, split["unseen_text_evaluable_rows"]),
        ):
            with self.subTest(denominator=denominator):
                classifier, policy = subset["classifier"], subset["policy_metrics"]
                accepted = [row for row in rows if row["disposition"] == "auto_routed"]
                reviewed = [row for row in rows if row["disposition"] == "needs_review"]
                counts = Counter(
                    (row["category_truth"], row["classifier_label"]) for row in rows
                )
                matrix = classifier["confusion_matrix"]
                self.assertEqual(
                    matrix,
                    [
                        [counts[actual, predicted] for predicted in labels]
                        for actual in labels
                    ],
                )
                self.assertEqual(denominator, len(rows))
                self.assertEqual(denominator, sum(map(sum, matrix)))
                self.assertEqual(denominator, policy["evaluated"])
                self.assertEqual(
                    denominator, policy["accepted"] + policy["review_count"]
                )
                self.assertEqual(policy["accepted"], len(accepted))
                self.assertEqual(policy["review_count"], len(reviewed))
                self.assertEqual(
                    policy["correct_accepted"],
                    sum(
                        row["assigned_label"] == row["category_truth"]
                        for row in accepted
                    ),
                )
                self.assertEqual(list(classifier["per_class"]), labels)
                self.assertEqual(list(policy["per_class"]), labels)

        with Image.open(FROZEN / "confusion_matrix.png") as matrix_image:
            self.assertEqual(matrix_image.format, "PNG")
            matrix_image.verify()
        report = (FROZEN / "model_report.md").read_text(encoding="utf-8")
        self.assertIn(f"Triage evaluation for {manifest['run_id']}", report)
        self.assertIn(f"Frozen classifier {manifest['model']}", report)
        self.assertIn(f"{len(eligible)} were evaluable", report)
        self.assertIn(f"{len(unseen)} evaluable tickets", report)

    def test_original_case_results_keep_clear_accuracy_and_review_workload_separate(
        self,
    ) -> None:
        metrics: evaluate._EvaluationMetrics = json.loads(
            (FROZEN / "metrics.json").read_text(encoding="utf-8")
        )
        cases = evaluate._load_original_cases(
            evaluate.ORIGINAL_CASES, metrics["label_order"]
        )
        with (FROZEN / "original_case_results.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            results = {row["case_id"]: row for row in csv.DictReader(file)}

        self.assertEqual(set(results), {case.case_id for case in cases})
        clear = [case for case in cases if case.expected_label is not None]
        review = [case for case in cases if case.expected_label is None]
        self.assertEqual(
            Counter(case.expected_label for case in clear), dict.fromkeys(ROUTES, 5)
        )
        self.assertEqual(len(review), 7)
        published = metrics["original_cases"]
        self.assertEqual(published["clear_cases"], len(clear))
        self.assertEqual(published["review_preferred_cases"], len(review))
        self.assertEqual(
            published["clear_correct"],
            sum(
                results[case.case_id]["classifier_label"] == case.expected_label
                for case in clear
            ),
        )
        self.assertEqual(
            published["review_preferred_deferred"],
            sum(
                results[case.case_id]["disposition"] == "needs_review"
                for case in review
            ),
        )
