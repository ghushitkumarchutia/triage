from collections.abc import Mapping
from dataclasses import dataclass
from operator import itemgetter
from typing import Literal, TypedDict


class Route(TypedDict):
    display_name: str
    department: str


ROUTES: dict[str, Route] = {
    "Fileservice": {
        "display_name": "File Services",
        "department": "Infrastructure Support",
    },
    "Support general": {
        "display_name": "General Support",
        "department": "IT Service Desk",
    },
    "Software": {
        "display_name": "Software",
        "department": "Application Support",
    },
    "O365": {
        "display_name": "Office 365",
        "department": "Collaboration Support",
    },
    "Active Directory": {
        "display_name": "Active Directory",
        "department": "Identity and Access",
    },
    "Computer-Services": {
        "display_name": "Computer Services",
        "department": "Endpoint Support",
    },
    "EOL": {
        "display_name": "End of Life",
        "department": "Asset Lifecycle",
    },
}


class RoutingPolicy(TypedDict):
    mode: Literal["threshold", "review_all"]
    threshold: float | None


@dataclass(frozen=True)
class RoutingDecision:
    status: Literal["auto_routed", "needs_review"]
    review_reason: (
        Literal["insufficient_evidence", "below_threshold", "review_all"] | None
    ) = None
    predicted_label: str | None = None
    score: float | None = None
    suggested_team: str | None = None
    assigned_label: str | None = None
    assigned_team: str | None = None


def decide_route(
    probabilities: Mapping[str, float],
    known_feature_count: int,
    threshold: float | None,
    routes: Mapping[str, Route] = ROUTES,
) -> RoutingDecision:
    if known_feature_count <= 0 or not probabilities:
        return RoutingDecision("needs_review", review_reason="insufficient_evidence")

    label, score = max(probabilities.items(), key=itemgetter(1))
    if sum(value == score for value in probabilities.values()) != 1:
        return RoutingDecision("needs_review", review_reason="insufficient_evidence")

    team = routes[label]["department"]
    if threshold is not None and score >= threshold:
        return RoutingDecision(
            "auto_routed",
            predicted_label=label,
            score=score,
            suggested_team=team,
            assigned_label=label,
            assigned_team=team,
        )
    return RoutingDecision(
        "needs_review",
        review_reason="review_all" if threshold is None else "below_threshold",
        predicted_label=label,
        score=score,
        suggested_team=team,
    )
