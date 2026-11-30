import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import Button

from triage import release, store
from triage.evaluate import _EvaluationMetrics
from triage.routing import RoutingDecision, decide_route

APP = Path(__file__).resolve().parents[1] / "app.py"
RUN_ID = "demo-v1"
FROZEN = release.ARTIFACTS_DIR / RUN_ID
PENDING = decide_route({"Fileservice": 0.45, "Software": 0.30, "O365": 0.25}, 3, 0.5)
AUTOMATIC = decide_route({"Fileservice": 0.80, "Software": 0.20}, 3, 0.5)


class AppTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.database = root / "var" / "tickets.sqlite3"
        self.artifacts = root / "artifacts"
        self.bundle = self.artifacts / RUN_ID
        self.bundle.mkdir(parents=True)
        for name in (
            "manifest.json",
            "pipeline.joblib",
            "metrics.json",
            "confusion_matrix.png",
        ):
            copyfile(FROZEN / name, self.bundle / name)
        self.enterContext(patch.object(store, "DB_PATH", self.database))
        self.enterContext(patch.object(release, "ARTIFACTS_DIR", self.artifacts))

    def start(self, view: str = "Submit") -> AppTest:
        app = AppTest.from_file(APP, default_timeout=15).run()
        self.assertFalse(app.exception)
        if view != "Submit":
            self.navigate(app, view)
        return app

    def navigate(self, app: AppTest, view: str) -> None:
        app.radio(key="view").set_value(view).run()
        self.assertFalse(app.exception)

    def button(self, app: AppTest, label: str) -> Button:
        return next(button for button in app.button if button.label == label)

    def submit(self, app: AppTest, draft: str | None = None) -> None:
        if draft is not None:
            app.text_area[0].set_value(draft)
        self.button(app, "Submit ticket").click().run()
        self.assertFalse(app.exception)

    def review(self, app: AppTest, ticket_id: int, label: str) -> None:
        app.selectbox(key=f"review_category_{ticket_id}").set_value(label)
        self.button(app, "Save review").click().run()
        self.assertFalse(app.exception)

    def seed(
        self,
        token: str = "seed",
        decision: RoutingDecision = PENDING,
        description: str = "Fictional shared folder request",
    ) -> store.Ticket:
        store.initialize_db(self.database)
        return store.submit_ticket(
            description,
            submission_token=token,
            model_run_id=RUN_ID,
            decision=decision,
            db_path=self.database,
            artifacts_dir=self.artifacts,
        )

    def history(self, ticket_id: int) -> store.TicketHistory:
        history = store.get_ticket_history(ticket_id, db_path=self.database)
        assert history is not None
        return history

    def test_first_launch_creates_a_database_and_empty_history(self) -> None:
        self.assertFalse(self.database.exists())
        app = self.start()
        self.assertTrue(self.database.is_file())
        self.assertEqual(app.header[0].value, "Submit a ticket")
        self.assertIn(
            "Use a fictional or sanitized description.",
            [item.value for item in app.caption],
        )
        self.assertFalse(self.button(app, "Submit ticket").disabled)

        self.navigate(app, "Review/History")
        self.assertEqual(app.header[0].value, "Review / History")
        self.assertIn("No tickets yet", app.info[0].value)
        self.assertFalse(app.selectbox)

    def test_success_clears_draft_and_rotates_token_for_an_identical_new_ticket(
        self,
    ) -> None:
        app = self.start()
        first_token = app.session_state["submission_token"]
        draft = "  Shared project folder is empty after the backup.  "

        self.submit(app, draft)
        self.assertEqual(app.success[0].value, "Ticket #1 saved.")
        self.assertEqual(app.text_area[0].value, "")
        self.assertNotEqual(app.session_state["submission_token"], first_token)
        self.assertIn(
            "Original prediction", [heading.value for heading in app.subheader]
        )
        self.assertIn(
            "Assignment at submission", [heading.value for heading in app.subheader]
        )

        self.submit(app, draft)
        self.assertEqual(app.success[0].value, "Ticket #2 saved.")
        records = store.list_tickets(db_path=self.database, pending_first=False)
        self.assertEqual(
            [ticket.description for ticket in records], [draft.strip()] * 2
        )
        self.assertEqual(records[0].submission_token, first_token)
        self.assertNotEqual(records[1].submission_token, first_token)

    def test_submit_accepts_5000_astral_letters_and_rejects_5001(self) -> None:
        app = self.start()
        letter = "\U00010428"
        self.assertEqual(app.text_area[0].proto.max_chars, 0)

        self.submit(app, letter * 5001)
        self.assertIn("at most 5,000 characters", app.error[0].value)
        self.assertEqual(app.text_area[0].value, letter * 5001)
        self.assertEqual(store.list_tickets(db_path=self.database), [])

        self.submit(app, letter * 5000)
        ticket = store.list_tickets(db_path=self.database)[0]
        self.assertEqual(len(ticket.description), 5000)
        self.assertEqual(
            ticket.original_decision.review_reason, "insufficient_evidence"
        )
        self.assertIsNone(ticket.assigned_team)

    def test_locked_submission_keeps_draft_and_token_through_navigation_and_retry(
        self,
    ) -> None:
        app = self.start()
        token = app.session_state["submission_token"]
        draft = "Multiline fictional request\nCafé printer queue"
        with closing(sqlite3.connect(self.database, autocommit=True)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            self.submit(app, draft)
            self.assertIn("draft is ready to retry", app.error[0].value)
            self.assertFalse(app.success)

        self.assertEqual(store.list_tickets(db_path=self.database), [])
        self.navigate(app, "Review/History")
        self.navigate(app, "Submit")
        self.assertEqual(app.text_area[0].value, draft)
        self.assertEqual(app.session_state["submission_token"], token)

        self.submit(app)
        records = store.list_tickets(db_path=self.database)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].description, draft)
        self.assertEqual(records[0].submission_token, token)

    def test_history_reopens_a_corrected_automatic_ticket_with_plain_text_and_reviews(
        self,
    ) -> None:
        text = "**Fictional** shared folder <b>request</b>"
        original = self.seed("auto", AUTOMATIC, text)
        pending = self.seed("pending")
        app = self.start("Review/History")
        self.assertEqual(
            app.dataframe[0].value["Ticket"].tolist(), [pending.id, original.id]
        )
        app.radio(key="ticket_order").set_value("Chronological").run()
        self.assertFalse(app.exception)
        self.assertEqual(
            app.dataframe[0].value["Ticket"].tolist(), [original.id, pending.id]
        )
        app.selectbox(key="selected_ticket").set_value(original.id).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text[0].value, text)
        self.assertNotIn(text, [element.value for element in app.markdown])

        self.review(app, original.id, "Active Directory")
        self.assertIn("Identity and Access", app.success[0].value)
        self.review(app, original.id, "O365")
        self.assertIn("Collaboration Support", app.success[0].value)
        self.assertEqual(app.selectbox(key="selected_ticket").value, original.id)
        self.assertEqual(
            app.selectbox(key="selected_ticket").options,
            [f"#{original.id}", f"#{pending.id}"],
        )

        reopened = self.start("Review/History")
        reopened.selectbox(key="selected_ticket").set_value(original.id).run()
        self.assertFalse(reopened.exception)
        self.assertIn(
            f"Model run {RUN_ID}", " ".join(item.value for item in reopened.caption)
        )
        self.assertEqual(
            reopened.dataframe[1].value["Category"].tolist(),
            ["Active Directory", "Office 365"],
        )
        self.assertEqual(self.history(original.id).ticket.original_decision, AUTOMATIC)
        self.assertEqual(
            self.history(original.id).ticket.assigned_team, "Collaboration Support"
        )

    def test_stale_review_reloads_history_and_preserves_the_selected_category(
        self,
    ) -> None:
        ticket = self.seed()
        app = self.start("Review/History")
        external = store.review_ticket(
            ticket.id,
            "Software",
            expected_review_id=None,
            db_path=self.database,
            artifacts_dir=self.artifacts,
        )
        self.review(app, ticket.id, "Active Directory")
        self.assertIn("updated history", app.warning[0].value)
        self.assertFalse(app.success)
        self.assertEqual(self.history(ticket.id).reviews, (external,))
        self.assertEqual(app.dataframe[1].value["Category"].tolist(), ["Software"])
        self.assertEqual(
            app.selectbox(key=f"review_category_{ticket.id}").value, "Active Directory"
        )

        self.button(app, "Save review").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(
            [review.selected_label for review in self.history(ticket.id).reviews],
            ["Software", "Active Directory"],
        )

    def test_locked_review_preserves_the_selected_category_on_retry(self) -> None:
        ticket = self.seed()
        app = self.start("Review/History")
        with closing(sqlite3.connect(self.database, autocommit=True)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            self.review(app, ticket.id, "Active Directory")
            self.assertIn("selected category is ready to retry", app.error[0].value)
            self.assertFalse(app.success)

        self.assertEqual(self.history(ticket.id).reviews, ())
        self.navigate(app, "Submit")
        self.navigate(app, "Review/History")
        self.assertEqual(
            app.selectbox(key=f"review_category_{ticket.id}").value, "Active Directory"
        )
        self.button(app, "Save review").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(
            self.history(ticket.id).ticket.assigned_team, "Identity and Access"
        )

    def test_missing_pipeline_disables_submit_but_keeps_history_reviews_and_metrics(
        self,
    ) -> None:
        ticket = self.seed()
        (self.bundle / "pipeline.joblib").unlink()
        app = self.start()
        self.assertIn("Local model unavailable", app.error[0].value)
        self.assertIn("git restore", app.code[0].value)
        self.assertTrue(self.button(app, "Submit ticket").disabled)

        self.navigate(app, "Review/History")
        self.assertEqual(app.text[0].value, ticket.description)
        self.review(app, ticket.id, "Software")
        self.assertIn("Application Support", app.success[0].value)
        self.navigate(app, "Model Performance")
        self.assertTrue(app.metric)

    def test_missing_metrics_disables_only_model_performance(self) -> None:
        (self.bundle / "metrics.json").unlink()
        app = self.start("Model Performance")
        self.assertIn("Model Performance is unavailable", app.warning[0].value)
        self.assertFalse(app.metric)

        self.navigate(app, "Submit")
        self.submit(app, "Fictional printer paper jam")
        self.assertEqual(app.success[0].value, "Ticket #1 saved.")
        self.navigate(app, "Review/History")
        self.assertEqual(app.text[0].value, "Fictional printer paper jam")

    def test_damaged_database_prompts_recovery_and_keeps_frozen_metrics_readable(
        self,
    ) -> None:
        self.database.parent.mkdir()
        contents = b"Invalid SQLite contents"
        self.database.write_bytes(contents)

        app = self.start()
        self.assertTrue(self.button(app, "Submit ticket").disabled)
        self.assertIn("Restore a known-good backup", app.info[0].value)
        self.navigate(app, "Review/History")
        self.assertIn("database is unavailable", app.error[0].value)
        self.assertIn("Restore a known-good backup", app.info[0].value)
        self.assertFalse(app.dataframe)
        self.navigate(app, "Model Performance")
        self.assertTrue(app.metric)
        self.assertEqual(self.database.read_bytes(), contents)

    def test_dashboard_uses_released_denominators_metrics_classes_and_matrix(
        self,
    ) -> None:
        metrics: _EvaluationMetrics = json.loads(
            (self.bundle / "metrics.json").read_text(encoding="utf-8")
        )
        manifest = release.load_manifest(RUN_ID, self.artifacts)
        app = self.start("Model Performance")
        self.assertEqual(app.header[0].value, "Model Performance")
        self.assertIn(
            f"Model run {RUN_ID} · {manifest['model']}",
            " ".join(item.value for item in app.caption),
        )

        for label, subset in (
            ("Official test", metrics["official_test"]),
            ("Unseen text", metrics["unseen_text"]),
        ):
            with self.subTest(split=label):
                app.radio(key="test_split").set_value(label).run()
                self.assertFalse(app.exception)
                shown = {item.label: item.value for item in app.metric}
                policy = subset["policy_metrics"]
                accepted = policy["accepted_accuracy"]
                self.assertEqual(shown["Evaluable tickets"], str(policy["evaluated"]))
                self.assertEqual(shown["Sent to review"], str(policy["review_count"]))
                self.assertEqual(
                    shown["Macro F1"], f"{subset['classifier']['macro_f1']:.4f}"
                )
                self.assertEqual(
                    shown["Accepted accuracy"],
                    "Not applicable" if accepted is None else f"{accepted:.2%}",
                )
                self.assertEqual(
                    app.dataframe[0].value["Category"].tolist(),
                    [
                        manifest["routing_map"][key]["display_name"]
                        for key in manifest["label_order"]
                    ],
                )
                self.assertEqual(len(app.get("image")), 1)
