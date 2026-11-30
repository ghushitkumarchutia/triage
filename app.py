from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import streamlit as st
from PIL import Image

from triage.predict import predict_ticket
from triage.release import (
    ARTIFACTS_DIR,
    Manifest,
    load_manifest,
    load_release,
    release_path,
)
from triage.routing import ROUTES, Route
from triage.store import (
    DB_PATH,
    StaleReviewError,
    Ticket,
    get_ticket_history,
    initialize_db,
    list_tickets,
    review_ticket,
    submit_ticket,
)

if TYPE_CHECKING:
    from triage.evaluate import _EvaluationMetrics, _SubsetMetrics

RUN_ID = "demo-v1"
_STATUS = {
    "auto_routed": "Auto-routed",
    "needs_review": "Needs review",
    "reviewed": "Reviewed",
}
_REVIEW_REASON = {
    "insufficient_evidence": "Insufficient evidence",
    "below_threshold": "Below the routing cutoff",
    "review_all": "This release sends every ticket to review",
}


def _percent(value: float | None) -> str:
    return f"{value:.2%}" if value is not None else "Not applicable"


def _utc(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M:%S UTC")


def _category(label: str | None, routes: Mapping[str, Route]) -> str:
    if label is None:
        return "Unassigned"
    route = routes.get(label)
    return route["display_name"] if route else label


def _database_error(error: OSError | sqlite3.Error) -> None:
    code = getattr(error, "sqlite_errorcode", 0)
    if code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        st.error("The ticket database is busy. Wait for the other operation and retry.")
    else:
        st.error("The ticket database is unavailable.")
        st.info(
            "Keep the existing database file. Restore a known-good backup at "
            f"`{DB_PATH}` and reload Triage."
        )


def _database_ready() -> bool:
    try:
        initialize_db(DB_PATH)
    except (OSError, sqlite3.Error) as error:
        _database_error(error)
        return False
    return True


def _model_error(error: OSError | ValueError) -> None:
    st.error(f"Local model unavailable. {error}")
    if "incompatible environment" in str(error):
        st.write(
            "Activate the Python version recorded in the manifest and install the pins."
        )
        st.code("python -m pip install -r requirements.txt", language="bash")
    else:
        st.write("From the repository root, restore the checked-in model and manifest.")
        st.code(
            f"git restore --source=HEAD -- artifacts/{RUN_ID}/pipeline.joblib "
            f"artifacts/{RUN_ID}/manifest.json",
            language="bash",
        )


def _ticket_decisions(
    ticket: Ticket, routes: Mapping[str, Route], *, initial_assignment: bool = False
) -> None:
    prediction, assignment = st.columns(2, gap="medium")
    original = ticket.original_decision
    with prediction.container(border=True):
        st.subheader("Original prediction")
        st.badge(
            _STATUS[original.status],
            color="blue" if original.status == "auto_routed" else "orange",
        )
        if original.predicted_label is not None:
            st.write(_category(original.predicted_label, routes))
            st.write(f"Estimated probability · {_percent(original.score)}")
            st.write(f"Suggested team · {original.suggested_team}")
        if original.review_reason:
            st.caption(_REVIEW_REASON[original.review_reason])
    with assignment.container(border=True):
        st.subheader(
            "Assignment at submission" if initial_assignment else "Current assignment"
        )
        decision = original if initial_assignment else ticket
        st.badge(
            _STATUS[decision.status],
            color="orange" if decision.status == "needs_review" else "green",
        )
        st.write(_category(decision.assigned_label, routes))
        if decision.assigned_team is not None:
            st.write(f"Team · {decision.assigned_team}")


def _submit_view() -> None:
    st.header("Submit a ticket")
    st.caption("Use a fictional or sanitized description.")
    ready = _database_ready()
    try:
        release = load_release(RUN_ID, ARTIFACTS_DIR)
    except (OSError, ValueError) as error:
        release = None
        _model_error(error)

    state = st.session_state
    if "submission_token" not in state:
        state["submission_token"] = uuid4().hex
    token: str = state["submission_token"]
    with st.form(f"submission_{token}", clear_on_submit=False):
        description = st.text_area(
            "Ticket description",
            value=state.get("submission_draft", ""),
            key=f"submission_text_{token}",
            height=190,
        )
        submitted = st.form_submit_button(
            "Submit ticket", type="primary", disabled=release is None or not ready
        )

    if submitted:
        draft = description or ""
        state["submission_draft"] = draft
        if release is not None and ready:
            try:
                ticket = submit_ticket(
                    draft,
                    submission_token=token,
                    model_run_id=release.manifest["run_id"],
                    decision=predict_ticket(release, draft),
                    db_path=DB_PATH,
                    artifacts_dir=ARTIFACTS_DIR,
                )
            except ValueError as error:
                st.error(str(error))
            except OSError, sqlite3.Error:
                st.error("The ticket could not be saved. Your draft is ready to retry.")
            else:
                state["last_submission"] = ticket
                state["submission_token"] = uuid4().hex
                state["submission_draft"] = ""
                st.rerun()
        return

    saved: Ticket | None = state.get("last_submission")
    if saved is not None:
        routes = (
            release.manifest["routing_map"]
            if release is not None and saved.model_run_id == release.manifest["run_id"]
            else ROUTES
        )
        st.success(f"Ticket #{saved.id} saved.")
        st.caption(f"Model run · {saved.model_run_id}")
        _ticket_decisions(saved, routes, initial_assignment=True)


def _save_review(
    ticket_id: int, displayed_review_id: int | None, widget_key: str
) -> None:
    state = st.session_state
    selected: str | None = state.get(widget_key)
    if selected is None:
        state["review_notice"] = (
            ticket_id,
            "error",
            "Choose a category before saving.",
        )
        return

    drafts: dict[int, str] = state.setdefault("review_drafts", {})
    drafts[ticket_id] = selected
    try:
        review = review_ticket(
            ticket_id,
            selected,
            expected_review_id=displayed_review_id,
            db_path=DB_PATH,
            artifacts_dir=ARTIFACTS_DIR,
        )
    except StaleReviewError:
        state["review_notice"] = (
            ticket_id,
            "warning",
            "This ticket changed. Check the updated history before saving again.",
        )
    except OSError, ValueError, LookupError, sqlite3.Error:
        state["review_notice"] = (
            ticket_id,
            "error",
            "The review could not be saved. Your selected category is ready to retry.",
        )
    else:
        drafts.pop(ticket_id, None)
        state["review_notice"] = (
            ticket_id,
            "success",
            f"Review saved. Assigned to {review.assigned_team}.",
        )


def _review_form(ticket: Ticket, manifest: Manifest) -> None:
    labels = manifest["label_order"]
    routes = manifest["routing_map"]
    drafts: dict[int, str] = st.session_state.get("review_drafts", {})
    default = drafts.get(
        ticket.id, ticket.assigned_label or ticket.original_decision.predicted_label
    )
    index = labels.index(default) if default is not None and default in labels else None
    widget_key = f"review_category_{ticket.id}"
    with st.form(f"review_{ticket.id}", clear_on_submit=False, enter_to_submit=False):
        st.selectbox(
            "Review category",
            labels,
            index=index,
            format_func=lambda label: routes[label]["display_name"],
            placeholder="Choose a category",
            key=widget_key,
        )
        st.form_submit_button(
            "Save review",
            type="primary",
            on_click=_save_review,
            args=(ticket.id, ticket.latest_review_id, widget_key),
        )


def _history_view() -> None:
    st.header("Review / History")
    if not _database_ready():
        return

    order = st.radio(
        "Ticket order",
        ("Pending first", "Chronological"),
        horizontal=True,
        key="ticket_order",
    )
    try:
        tickets = list_tickets(db_path=DB_PATH, pending_first=order != "Chronological")
    except (OSError, sqlite3.Error) as error:
        _database_error(error)
        return
    if not tickets:
        st.info("No tickets yet. Submit a ticket to begin.")
        return

    st.dataframe(
        [
            {
                "Ticket": ticket.id,
                "Created (UTC)": _utc(ticket.created_at).removesuffix(" UTC"),
                "Status": _STATUS[ticket.status],
                "Assigned team": ticket.assigned_team or "Unassigned",
            }
            for ticket in tickets
        ],
        hide_index=True,
    )
    selected = st.selectbox(
        "Ticket",
        [ticket.id for ticket in tickets],
        format_func=lambda ticket_id: f"#{ticket_id}",
        key="selected_ticket",
    )
    if not isinstance(selected, int):
        return
    try:
        history = get_ticket_history(selected, db_path=DB_PATH)
    except (OSError, sqlite3.Error) as error:
        _database_error(error)
        return
    if history is None:
        st.info("This ticket is unavailable.")
        return

    ticket = history.ticket
    try:
        manifest = load_manifest(ticket.model_run_id, ARTIFACTS_DIR)
    except OSError, ValueError:
        manifest = None
    routes = manifest["routing_map"] if manifest is not None else ROUTES
    st.subheader(f"Ticket #{ticket.id}")
    st.caption(f"{_utc(ticket.created_at)} · Model run {ticket.model_run_id}")
    st.text(ticket.description, width="stretch")
    _ticket_decisions(ticket, routes)

    st.subheader("Review history")
    if history.reviews:
        st.dataframe(
            [
                {
                    "Review": review.id,
                    "Reviewed (UTC)": _utc(review.reviewed_at).removesuffix(" UTC"),
                    "Category": _category(review.selected_label, routes),
                    "Assigned team": review.assigned_team,
                }
                for review in history.reviews
            ],
            hide_index=True,
        )
    else:
        st.caption("No reviews yet.")

    notice = st.session_state.pop("review_notice", None)
    if notice is not None and notice[0] == ticket.id:
        {"success": st.success, "warning": st.warning, "error": st.error}[notice[1]](
            notice[2]
        )
    if manifest is None:
        st.warning(
            "Restore this ticket's original release manifest to save another review."
        )
    else:
        _review_form(ticket, manifest)


def _read_metrics(directory: Path, manifest: Manifest) -> _EvaluationMetrics:
    raw = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    identity = {
        "run_id": manifest["run_id"],
        "model": manifest["model"],
        "pipeline_sha256": manifest["pipeline_sha256"],
        "label_order": manifest["label_order"],
        "policy": manifest["policy"],
    }
    if not isinstance(raw, dict) or any(
        raw.get(key) != value for key, value in identity.items()
    ):
        raise ValueError("Metrics do not match the frozen release.")
    metrics = cast("_EvaluationMetrics", raw)
    split = metrics["test_split"]
    labels = manifest["label_order"]
    for subset, evaluated in (
        (metrics["official_test"], split["evaluable_rows"]),
        (metrics["unseen_text"], split["unseen_text_evaluable_rows"]),
    ):
        classifier, policy = subset["classifier"], subset["policy_metrics"]
        matrix = classifier["confusion_matrix"]
        if (
            len(matrix) != len(labels)
            or any(len(row) != len(labels) for row in matrix)
            or sum(map(sum, matrix)) != evaluated
            or policy["evaluated"] != evaluated
            or policy["accepted"] + policy["review_count"] != evaluated
            or set(classifier["per_class"]) != set(labels)
            or set(policy["per_class"]) != set(labels)
        ):
            raise ValueError("Evaluation counts do not match the released splits.")
    return metrics


def _performance_subset(subset: _SubsetMetrics, manifest: Manifest) -> None:
    classifier, policy = subset["classifier"], subset["policy_metrics"]
    with st.container(border=True):
        st.subheader("Classifier")
        size, accuracy, macro, weighted = st.columns(4)
        size.metric("Evaluable tickets", policy["evaluated"])
        accuracy.metric("Accuracy", _percent(classifier["accuracy"]))
        macro.metric("Macro F1", f"{classifier['macro_f1']:.4f}")
        weighted.metric("Weighted F1", f"{classifier['weighted_f1']:.4f}")

    with st.container(border=True):
        st.subheader("Routing")
        coverage, accepted, review = st.columns(3)
        coverage.metric("Auto-route coverage", _percent(policy["coverage"]))
        accepted.metric("Accepted accuracy", _percent(policy["accepted_accuracy"]))
        review.metric("Sent to review", policy["review_count"])
        st.caption(
            f"{policy['correct_accepted']} correct assignments of {policy['accepted']} "
            f"auto-routed · {_percent(policy['review_fraction'])} sent to review"
        )

    st.subheader("Performance by true category")
    rows = []
    for label in manifest["label_order"]:
        item = classifier["per_class"][label]
        routing = policy["per_class"][label]
        rows.append(
            {
                "Category": _category(label, manifest["routing_map"]),
                "Support": item["support"],
                "Precision": f"{item['precision']:.4f}",
                "Recall": f"{item['recall']:.4f}",
                "F1": f"{item['f1']:.4f}",
                "Auto-routed": routing["accepted"],
                "Coverage": _percent(routing["coverage"]),
            }
        )
    st.dataframe(rows, hide_index=True)


def _performance_view() -> None:
    st.header("Model Performance")
    try:
        directory = release_path(RUN_ID, ARTIFACTS_DIR)
        manifest = load_manifest(RUN_ID, ARTIFACTS_DIR)
        metrics = _read_metrics(directory, manifest)
    except (OSError, KeyError, TypeError, ValueError) as error:
        st.warning(f"Model Performance is unavailable. {error}")
        return

    threshold = manifest["policy"]["threshold"]
    policy = (
        f"Routing cutoff {threshold:.2f}" if threshold is not None else "Review all"
    )
    st.caption(f"Model run {manifest['run_id']} · {manifest['model']} · {policy}")
    selection = st.radio(
        "Evaluation split",
        ("Official test", "Unseen text"),
        horizontal=True,
        key="test_split",
    )
    try:
        split = metrics["test_split"]
        if selection == "Unseen text":
            matches = split["evaluable_training_text_overlap"]
            st.caption(f"Excluded {matches} exact matches to normalized training text.")
            _performance_subset(metrics["unseen_text"], manifest)
        else:
            evaluated = split["evaluable_rows"]
            official = split["official_rows"]
            st.caption(
                f"{evaluated} of {official} official tickets evaluable"
                f" · {split['excluded_rows']} excluded"
            )
            _performance_subset(metrics["official_test"], manifest)

        cases = metrics["original_cases"]
        with st.container(border=True):
            st.subheader("Independent fictional cases")
            clear, ambiguous = st.columns(2)
            clear.metric("Clear-case accuracy", _percent(cases["clear_accuracy"]))
            clear.caption(f"{cases['clear_correct']} correct of {cases['clear_cases']}")
            ambiguous.metric(
                "Review-preferred cases deferred",
                f"{cases['review_preferred_deferred']} / "
                f"{cases['review_preferred_cases']}",
            )
    except KeyError, TypeError, ValueError:
        st.warning("The released metrics are incomplete.")
        return

    matrix_path = directory / "confusion_matrix.png"
    with st.expander(
        "Official test confusion matrix", expanded=selection != "Unseen text"
    ):
        try:
            with Image.open(matrix_path) as matrix:
                matrix.verify()
            st.image(
                str(matrix_path),
                caption="Actual category in rows, predicted category in columns",
                alt="Official test confusion matrix in the release's seven-label order",
                width="stretch",
            )
        except OSError, SyntaxError:
            st.warning("The released confusion matrix image is unavailable.")


def main() -> None:
    st.set_page_config(
        page_title="Triage", layout="wide", initial_sidebar_state="expanded"
    )
    with st.sidebar:
        st.title("Triage")
        st.caption("Local IT service desk")
        view = st.radio(
            "View", ("Submit", "Review/History", "Model Performance"), key="view"
        )
    if view == "Review/History":
        _history_view()
    elif view == "Model Performance":
        _performance_view()
    else:
        _submit_view()


if __name__ == "__main__":
    main()
