import math
import unittest

from triage.predict import validate_text
from triage.routing import ROUTES, RoutingDecision, decide_route


class RoutingTests(unittest.TestCase):
    def test_all_seven_source_labels_resolve_to_the_planned_names_and_teams(
        self,
    ) -> None:
        expected = {
            "Fileservice": ("File Services", "Infrastructure Support"),
            "Support general": ("General Support", "IT Service Desk"),
            "Software": ("Software", "Application Support"),
            "O365": ("Office 365", "Collaboration Support"),
            "Active Directory": ("Active Directory", "Identity and Access"),
            "Computer-Services": ("Computer Services", "Endpoint Support"),
            "EOL": ("End of Life", "Asset Lifecycle"),
        }
        self.assertEqual(list(ROUTES), list(expected))
        for label, (name, team) in expected.items():
            with self.subTest(label=label):
                decision = decide_route({label: 1.0}, 1, 0.5)
                self.assertEqual(ROUTES[label]["display_name"], name)
                self.assertEqual(decision.suggested_team, team)
                self.assertEqual(decision.assigned_team, team)
                self.assertEqual(decision.assigned_label, label)

    def test_cutoff_compares_the_unrounded_score_and_accepts_equality(self) -> None:
        cutoff = 0.5
        for score, accepted in (
            (math.nextafter(cutoff, -math.inf), False),
            (cutoff, True),
            (math.nextafter(cutoff, math.inf), True),
        ):
            with self.subTest(score=score):
                decision = decide_route(
                    {"Fileservice": score, "Software": 0.3, "O365": 0.7 - score},
                    4,
                    cutoff,
                )
                self.assertEqual(decision.predicted_label, "Fileservice")
                self.assertEqual(decision.score, score)
                self.assertEqual(decision.suggested_team, "Infrastructure Support")
                if accepted:
                    self.assertEqual(decision.status, "auto_routed")
                    self.assertIsNone(decision.review_reason)
                    self.assertEqual(decision.assigned_label, "Fileservice")
                    self.assertEqual(decision.assigned_team, "Infrastructure Support")
                else:
                    self.assertEqual(decision.status, "needs_review")
                    self.assertEqual(decision.review_reason, "below_threshold")
                    self.assertIsNone(decision.assigned_label)
                    self.assertIsNone(decision.assigned_team)

    def test_tie_and_zero_features_leave_no_suggestion_or_assignment(self) -> None:
        expected = RoutingDecision("needs_review", "insufficient_evidence")
        self.assertEqual(
            decide_route({"Fileservice": 0.5, "Software": 0.5}, 4, 0.5), expected
        )
        self.assertEqual(
            decide_route({"Fileservice": 0.99, "Software": 0.01}, 0, 0.5), expected
        )

    def test_review_all_keeps_a_supported_suggestion_unassigned(self) -> None:
        self.assertEqual(
            decide_route({"EOL": 1.0}, 5, None),
            RoutingDecision(
                "needs_review", "review_all", "EOL", 1.0, "Asset Lifecycle"
            ),
        )


class TicketTextTests(unittest.TestCase):
    def test_accepts_acronyms_unicode_letters_and_unicode_digits(self) -> None:
        for text in ("VPN", "Café", "印表機", "٥", "\U00010428"):
            with self.subTest(text=text):
                self.assertEqual(validate_text(f" \t{text}\n"), text)

    def test_rejects_empty_whitespace_and_punctuation_only_input(self) -> None:
        for text in ("", " \u2003\t\n "):
            with self.subTest(text=repr(text)):
                with self.assertRaisesRegex(ValueError, "Enter a ticket description"):
                    validate_text(text)
        with self.assertRaisesRegex(ValueError, "at least one letter or digit"):
            validate_text("?! — 🛰")

    def test_unicode_limit_counts_code_points_after_trimming(self) -> None:
        character = "\U00010428"
        self.assertEqual(validate_text(f" {character * 5000}\n"), character * 5000)
        with self.assertRaisesRegex(ValueError, "at most 5,000 characters"):
            validate_text(character * 5001)
