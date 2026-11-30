import json
import sqlite3
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

from triage import store
from triage.release import load_manifest
from triage.routing import RoutingDecision, decide_route

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_RUN = "historical"
PENDING = decide_route({"Fileservice": 0.45, "Software": 0.30, "O365": 0.25}, 3, 0.5)
AUTOMATIC = decide_route({"Fileservice": 0.80, "Software": 0.20}, 3, 0.5)


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.database = root / "local db" / "tickets.sqlite3"
        self.artifacts = root / "artifacts"
        manifest = load_manifest("demo-v1")
        for run_id, team in (
            ("demo-v1", "Identity and Access"),
            (HISTORICAL_RUN, "Legacy Identity Team"),
        ):
            manifest["run_id"] = run_id
            manifest["routing_map"]["Active Directory"]["department"] = team
            directory = self.artifacts / run_id
            directory.mkdir(parents=True)
            (directory / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
        store.initialize_db(self.database)

    def submit(
        self,
        token: str,
        decision: RoutingDecision = PENDING,
        description: str = "Member's café folder is missing",
    ) -> store.Ticket:
        return store.submit_ticket(
            description,
            submission_token=token,
            model_run_id=HISTORICAL_RUN,
            decision=decision,
            db_path=self.database,
            artifacts_dir=self.artifacts,
        )

    def review(
        self, ticket_id: int, label: str, revision: int | None = None
    ) -> store.Review:
        return store.review_ticket(
            ticket_id,
            label,
            expected_review_id=revision,
            db_path=self.database,
            artifacts_dir=self.artifacts,
        )

    def history(self, ticket_id: int) -> store.TicketHistory:
        history = store.get_ticket_history(ticket_id, db_path=self.database)
        assert history is not None
        return history

    def test_repeated_token_returns_original_and_new_token_accepts_the_same_text(
        self,
    ) -> None:
        original = self.submit("original")
        retried = self.submit("original", AUTOMATIC, "A different description")
        new = self.submit("new")

        self.assertEqual(retried, original)
        self.assertNotEqual(new.id, original.id)
        self.assertEqual(new.description, original.description)
        self.assertEqual(
            store.list_tickets(db_path=self.database, pending_first=False),
            [original, new],
        )

    def test_concurrent_submission_retries_create_one_record(self) -> None:
        start = Barrier(2, timeout=5)

        def send() -> store.Ticket:
            start.wait()
            return self.submit("shared-token")

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(send)
            second = executor.submit(send)
            self.assertEqual(first.result(timeout=8), second.result(timeout=8))
        self.assertEqual(len(store.list_tickets(db_path=self.database)), 1)

    def test_pending_ticket_is_unassigned_until_the_operator_confirms_it(self) -> None:
        pending = self.submit("pending")
        self.assertEqual(pending.status, "needs_review")
        self.assertIsNone(pending.assigned_label)
        self.assertIsNone(pending.assigned_team)
        self.assertEqual(
            pending.original_decision.suggested_team, "Infrastructure Support"
        )

        review = self.review(pending.id, "Fileservice")
        history = self.history(pending.id)

        self.assertEqual(history.reviews, (review,))
        self.assertEqual(history.ticket.status, "reviewed")
        self.assertEqual(history.ticket.assigned_label, "Fileservice")
        self.assertEqual(history.ticket.assigned_team, "Infrastructure Support")
        self.assertEqual(history.ticket.original_decision, pending.original_decision)

    def test_corrects_automatic_assignment_and_preserves_reviews_in_a_new_process(
        self,
    ) -> None:
        ticket = self.submit("automatic", AUTOMATIC)
        self.assertEqual(ticket.status, "auto_routed")
        self.assertEqual(ticket.assigned_team, "Infrastructure Support")
        first = self.review(ticket.id, "Active Directory")
        self.assertEqual(first.assigned_team, "Legacy Identity Team")
        second = self.review(ticket.id, "O365", first.id)
        self.assertEqual(second.assigned_team, "Collaboration Support")

        reopened = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, sys\n"
                "from dataclasses import asdict\n"
                "from pathlib import Path\n"
                "from triage.store import get_ticket_history\n"
                "history = get_ticket_history(\n"
                "    int(sys.argv[2]), db_path=Path(sys.argv[1]))\n"
                "print(json.dumps(asdict(history)))\n",
                str(self.database),
                str(ticket.id),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        result = json.loads(reopened.stdout)
        self.assertEqual(result["ticket"]["model_run_id"], HISTORICAL_RUN)
        self.assertEqual(result["ticket"]["original_decision"], asdict(AUTOMATIC))
        self.assertEqual(result["ticket"]["latest_review"], asdict(second))
        self.assertEqual(result["reviews"], [asdict(first), asdict(second)])
        self.assertEqual(
            self.history(ticket.id).ticket.assigned_team, "Collaboration Support"
        )

    def test_stale_review_does_not_write_and_can_retry_against_current_revision(
        self,
    ) -> None:
        ticket = self.submit("pending")
        first = self.review(ticket.id, "Software")

        with self.assertRaisesRegex(store.StaleReviewError, "ticket changed"):
            self.review(ticket.id, "O365")
        self.assertEqual(self.history(ticket.id).reviews, (first,))

        second = self.review(ticket.id, "O365", first.id)
        self.assertEqual(self.history(ticket.id).reviews, (first, second))

    def test_pending_first_and_chronological_order(self) -> None:
        automatic = self.submit("automatic", AUTOMATIC)
        pending = self.submit("pending")
        resolved = self.submit("resolved")
        self.review(resolved.id, "Software")

        queued = store.list_tickets(db_path=self.database)
        chronological = store.list_tickets(db_path=self.database, pending_first=False)
        self.assertEqual(
            [ticket.id for ticket in queued], [pending.id, resolved.id, automatic.id]
        )
        self.assertEqual(
            [ticket.id for ticket in chronological],
            [automatic.id, pending.id, resolved.id],
        )

    def test_commit_failures_roll_back_submission_and_review_before_retry(self) -> None:
        existing = self.submit("existing")
        with closing(sqlite3.connect(self.database, autocommit=True)) as reader:
            reader.execute("BEGIN")
            reader.execute("SELECT count(*) FROM tickets").fetchone()
            with self.assertRaisesRegex(sqlite3.OperationalError, "database is locked"):
                self.submit("blocked")
            with self.assertRaisesRegex(sqlite3.OperationalError, "database is locked"):
                self.review(existing.id, "Software")

        self.assertEqual(store.list_tickets(db_path=self.database), [existing])
        self.assertEqual(self.history(existing.id).reviews, ())
        new = self.submit("blocked")
        review = self.review(existing.id, "Software")
        self.assertNotEqual(new.id, existing.id)
        self.assertEqual(self.history(existing.id).reviews, (review,))

    def test_schema_rejects_invalid_scores_and_changes_to_saved_records(self) -> None:
        with self.assertRaises(sqlite3.IntegrityError):
            self.submit("invalid", replace(AUTOMATIC, score=1.5))
        self.assertEqual(store.list_tickets(db_path=self.database), [])

        ticket = self.submit("valid")
        review = self.review(ticket.id, "Software")
        with store._connect(self.database, "rw") as connection:
            self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "UPDATE tickets SET description = ? WHERE id = ?",
                    ("Changed", ticket.id),
                )
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute("DELETE FROM reviews WHERE id = ?", (review.id,))
        history = self.history(ticket.id)
        self.assertEqual(history.ticket.description, ticket.description)
        self.assertEqual(history.reviews, (review,))

    def test_startup_preserves_existing_damaged_and_empty_database_files(self) -> None:
        for name, contents in (("damaged", b"damaged database"), ("empty", b"")):
            with self.subTest(name=name):
                path = self.database.with_name(f"{name}.sqlite3")
                path.write_bytes(contents)
                with self.assertRaises(sqlite3.DatabaseError):
                    store.initialize_db(path)
                self.assertEqual(path.read_bytes(), contents)
