import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from triage.predict import validate_text
from triage.release import ARTIFACTS_DIR, load_manifest
from triage.routing import Route, RoutingDecision

DB_PATH = Path(__file__).resolve().parents[1] / "var" / "tickets.sqlite3"

_SCHEMA = """
CREATE TABLE tickets (
    id INTEGER PRIMARY KEY,
    submission_token TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    description TEXT NOT NULL,
    model_run_id TEXT NOT NULL,
    predicted_label TEXT,
    score REAL CHECK (score BETWEEN 0.0 AND 1.0),
    suggested_team TEXT,
    initial_status TEXT NOT NULL
        CHECK (initial_status IN ('auto_routed', 'needs_review')),
    review_reason TEXT CHECK (
        review_reason IN ('insufficient_evidence', 'below_threshold', 'review_all')
    ),
    initial_assigned_label TEXT,
    initial_assigned_team TEXT,
    CHECK (
        (predicted_label IS NULL AND score IS NULL AND suggested_team IS NULL)
        OR (
            predicted_label IS NOT NULL AND score IS NOT NULL
            AND suggested_team IS NOT NULL
        )
    ),
    CHECK (
        (
            initial_status = 'auto_routed'
            AND review_reason IS NULL
            AND predicted_label IS NOT NULL
            AND initial_assigned_label IS NOT NULL
            AND initial_assigned_team IS NOT NULL
            AND initial_assigned_label = predicted_label
            AND initial_assigned_team = suggested_team
        )
        OR (
            initial_status = 'needs_review'
            AND initial_assigned_label IS NULL
            AND initial_assigned_team IS NULL
            AND review_reason IS NOT NULL
            AND (
                (review_reason = 'insufficient_evidence' AND predicted_label IS NULL)
                OR (
                    review_reason IN ('below_threshold', 'review_all')
                    AND predicted_label IS NOT NULL
                )
            )
        )
    )
) STRICT;

CREATE TABLE reviews (
    id INTEGER PRIMARY KEY,
    ticket_id INTEGER NOT NULL REFERENCES tickets(id),
    reviewed_at TEXT NOT NULL,
    selected_label TEXT NOT NULL,
    assigned_team TEXT NOT NULL
) STRICT;

CREATE INDEX reviews_by_ticket ON reviews (ticket_id, id);

CREATE TRIGGER tickets_no_update BEFORE UPDATE ON tickets
BEGIN SELECT RAISE(ABORT, 'The original ticket is immutable.'); END;

CREATE TRIGGER tickets_no_delete BEFORE DELETE ON tickets
BEGIN SELECT RAISE(ABORT, 'The original ticket is immutable.'); END;

CREATE TRIGGER reviews_no_update BEFORE UPDATE ON reviews
BEGIN SELECT RAISE(ABORT, 'Reviews are append-only.'); END;

CREATE TRIGGER reviews_no_delete BEFORE DELETE ON reviews
BEGIN SELECT RAISE(ABORT, 'Reviews are append-only.'); END;

PRAGMA user_version = 1;
"""

_TICKET_SELECT = """
SELECT t.*, r.id AS latest_review_id, r.reviewed_at,
       r.selected_label, r.assigned_team AS reviewed_team
FROM tickets AS t
LEFT JOIN reviews AS r ON r.id = (
    SELECT id FROM reviews WHERE ticket_id = t.id ORDER BY id DESC LIMIT 1
)
"""


class StaleReviewError(RuntimeError):
    pass


@dataclass(frozen=True)
class Review:
    id: int
    ticket_id: int
    reviewed_at: str
    selected_label: str
    assigned_team: str


@dataclass(frozen=True)
class Ticket:
    id: int
    submission_token: str
    created_at: str
    description: str
    model_run_id: str
    original_decision: RoutingDecision
    latest_review: Review | None = None

    @property
    def status(self) -> Literal["auto_routed", "needs_review", "reviewed"]:
        return "reviewed" if self.latest_review else self.original_decision.status

    @property
    def assigned_label(self) -> str | None:
        if self.latest_review:
            return self.latest_review.selected_label
        return self.original_decision.assigned_label

    @property
    def assigned_team(self) -> str | None:
        if self.latest_review:
            return self.latest_review.assigned_team
        return self.original_decision.assigned_team

    @property
    def latest_review_id(self) -> int | None:
        return self.latest_review.id if self.latest_review else None


@dataclass(frozen=True)
class TicketHistory:
    ticket: Ticket
    reviews: tuple[Review, ...]


@contextmanager
def _connect(
    path: Path, mode: Literal["ro", "rw", "rwc"]
) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(
        f"{path.resolve().as_uri()}?mode={mode}",
        uri=True,
        timeout=1.0,
        autocommit=True,
    )
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
    finally:
        connection.close()


@contextmanager
def _transaction(connection: sqlite3.Connection, *, write: bool) -> Iterator[None]:
    connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
    try:
        yield
        connection.execute("COMMIT")
    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise


def initialize_db(db_path: Path = DB_PATH) -> None:
    if not db_path.exists():
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".tickets-", dir=db_path.parent) as temporary:
            staged = Path(temporary) / db_path.name
            with (
                _connect(staged, "rwc") as connection,
                _transaction(connection, write=True),
            ):
                connection.executescript(_SCHEMA)
            try:
                db_path.hardlink_to(staged)
            except FileExistsError:
                pass

    with _connect(db_path, "ro") as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_schema "
                "WHERE type = 'table' AND name IN ('tickets', 'reviews')"
            )
        }
        if version != 1 or tables != {"tickets", "reviews"}:
            raise sqlite3.DatabaseError("Unrecognized ticket database schema.")
        if [row[0] for row in connection.execute("PRAGMA quick_check")] != ["ok"]:
            raise sqlite3.DatabaseError("Ticket database failed its integrity check.")


def _timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _team_for(routes: Mapping[str, Route], label: str) -> str:
    if label not in routes:
        raise ValueError("Choose a category from the ticket's original release.")
    return routes[label]["department"]


def _ticket_from_row(row: sqlite3.Row) -> Ticket:
    review = None
    if row["latest_review_id"] is not None:
        review = Review(
            row["latest_review_id"],
            row["id"],
            row["reviewed_at"],
            row["selected_label"],
            row["reviewed_team"],
        )
    return Ticket(
        id=row["id"],
        submission_token=row["submission_token"],
        created_at=row["created_at"],
        description=row["description"],
        model_run_id=row["model_run_id"],
        original_decision=RoutingDecision(
            status=row["initial_status"],
            review_reason=row["review_reason"],
            predicted_label=row["predicted_label"],
            score=row["score"],
            suggested_team=row["suggested_team"],
            assigned_label=row["initial_assigned_label"],
            assigned_team=row["initial_assigned_team"],
        ),
        latest_review=review,
    )


def submit_ticket(
    description: str,
    *,
    submission_token: str,
    model_run_id: str,
    decision: RoutingDecision,
    db_path: Path = DB_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Ticket:
    if not isinstance(submission_token, str) or not submission_token.strip():
        raise ValueError("A submission token is required.")
    with _connect(db_path, "rw") as connection, _transaction(connection, write=True):
        existing = connection.execute(
            _TICKET_SELECT + "WHERE t.submission_token = ?", (submission_token,)
        ).fetchone()
        if existing is not None:
            return _ticket_from_row(existing)

        cleaned = validate_text(description)
        routes = load_manifest(model_run_id, artifacts_dir)["routing_map"]
        if (
            decision.predicted_label is not None
            and decision.suggested_team != _team_for(routes, decision.predicted_label)
        ):
            raise ValueError("The suggested team differs from the ticket's release.")

        created_at = _timestamp()
        inserted = connection.execute(
            """
            INSERT INTO tickets (
                submission_token, created_at, description, model_run_id,
                predicted_label, score, suggested_team, initial_status, review_reason,
                initial_assigned_label, initial_assigned_team
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING id
            """,
            (
                submission_token,
                created_at,
                cleaned,
                model_run_id,
                decision.predicted_label,
                decision.score,
                decision.suggested_team,
                decision.status,
                decision.review_reason,
                decision.assigned_label,
                decision.assigned_team,
            ),
        ).fetchone()
        assert inserted is not None
        return Ticket(
            inserted["id"],
            submission_token,
            created_at,
            cleaned,
            model_run_id,
            decision,
        )


def review_ticket(
    ticket_id: int,
    selected_label: str,
    *,
    expected_review_id: int | None,
    db_path: Path = DB_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Review:
    with _connect(db_path, "rw") as connection, _transaction(connection, write=True):
        row = connection.execute(
            _TICKET_SELECT + "WHERE t.id = ?", (ticket_id,)
        ).fetchone()
        if row is None:
            raise LookupError(f"Ticket {ticket_id} was not found.")
        if row["latest_review_id"] != expected_review_id:
            raise StaleReviewError(
                "This ticket changed. Reload it before saving a review."
            )

        routes = load_manifest(row["model_run_id"], artifacts_dir)["routing_map"]
        team = _team_for(routes, selected_label)
        reviewed_at = _timestamp()
        inserted = connection.execute(
            """
            INSERT INTO reviews (ticket_id, reviewed_at, selected_label, assigned_team)
            VALUES (?, ?, ?, ?) RETURNING id
            """,
            (ticket_id, reviewed_at, selected_label, team),
        ).fetchone()
        assert inserted is not None
        return Review(inserted["id"], ticket_id, reviewed_at, selected_label, team)


def list_tickets(
    *, db_path: Path = DB_PATH, pending_first: bool = True
) -> list[Ticket]:
    order = "ORDER BY t.created_at, t.id"
    if pending_first:
        order = (
            "ORDER BY (r.id IS NULL AND t.initial_status = 'needs_review') DESC, "
            "t.created_at DESC, t.id DESC"
        )
    with _connect(db_path, "ro") as connection:
        return [
            _ticket_from_row(row) for row in connection.execute(_TICKET_SELECT + order)
        ]


def get_ticket_history(
    ticket_id: int, *, db_path: Path = DB_PATH
) -> TicketHistory | None:
    with _connect(db_path, "ro") as connection, _transaction(connection, write=False):
        row = connection.execute(
            _TICKET_SELECT + "WHERE t.id = ?", (ticket_id,)
        ).fetchone()
        if row is None:
            return None
        reviews = tuple(
            Review(
                review["id"],
                review["ticket_id"],
                review["reviewed_at"],
                review["selected_label"],
                review["assigned_team"],
            )
            for review in connection.execute(
                "SELECT id, ticket_id, reviewed_at, selected_label, assigned_team "
                "FROM reviews WHERE ticket_id = ? ORDER BY id",
                (ticket_id,),
            )
        )
        return TicketHistory(_ticket_from_row(row), reviews)
