# Triage

Triage is a local IT service-desk prototype for classifying tickets into seven categories, suggesting a support team, and sending uncertain tickets to human review.

## Local setup

Use Git and standard 64-bit CPython 3.14.10 with SQLite. The reference environment uses macOS 27.2.1 on arm64 with SQLite 3.53.4. The initial interpreter build on this Mac is under the ignored `.venv/.python/` directory. [CPython 3.14.10 release](https://www.python.org/downloads/release/python-31410/)

From the repository root, use the following commands to recreate the environment with an installed CPython 3.14.10 interpreter.

```sh
python3.14 -m venv --without-scm-ignore-files .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -c "import sqlite3, sklearn, streamlit, pandas, numpy, scipy, joblib, matplotlib, jupyterlab"
```

On Windows PowerShell, create the environment with `py -3.14 -m venv --without-scm-ignore-files .venv` and activate it with `\.\.venv\Scripts\Activate.ps1`.

## Routing contract

The source labels are the stable keys and reporting order. The routing map defines each label’s display name and department. [Routing map](triage/routing.py)

Auto-routing requires a known feature, a unique top class, and an unrounded score at or above the selected cutoff. A supported prediction below cutoff retains its suggestion while its assignment is empty. Ties and zero-feature inputs leave both empty. Validation checks cutoffs from 0.00 to 1.00 in 0.05 steps and selects the highest coverage with at least 90% accepted accuracy across at least 30 accepted tickets. A coverage tie goes to the higher cutoff. Review all when no cutoff qualifies or neither learned model beats the baseline. [Development plan](dev/IT-Ticket-Triage-Development-Plan.md)

## Independent cases

The fixture has 42 fictional tickets written before model selection. Five clear cases per category use the exact source label. The remaining seven have an empty expected label and are marked review preferred. The descriptions include English, German, Portuguese and Spanish, plus terse requests and a typo. Observed results belong in the release report. [Original cases](tests/original_cases.csv)

[Predevelopment checks](dev/IT-Ticket-Triage-Predevelopment-Checks.md) · [Project structure and schedule](dev/IT-Ticket-Triage-Final-Structure-and-Two-Day-Plan.md)

AI assistance was used for the initial setup, routing map and fictional cases.
