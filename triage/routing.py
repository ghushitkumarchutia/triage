from typing import TypedDict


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
