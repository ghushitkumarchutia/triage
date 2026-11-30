import csv
import hashlib
import io
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from triage.routing import ROUTES

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
_CHECKSUMS_PATH = RAW_DIR.parent / "checksums.json"
_TRAINING_FILES = ("X_train.csv", "y_train.csv")
_DATA_FILES = (*_TRAINING_FILES, "X_test.csv", "y_test.csv")
_TRAINING_ROWS = 1572


def _expected_checksums() -> dict[str, str]:
    expected = json.loads(_CHECKSUMS_PATH.read_text(encoding="utf-8"))
    if (
        not isinstance(expected, dict)
        or set(expected) != set(_DATA_FILES)
        or not all(
            isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{32}", digest)
            for digest in expected.values()
        )
    ):
        raise ValueError("checksums.json must contain the four published MD5 digests")
    return {name: expected[name] for name in _DATA_FILES}


def _verified_bytes(path: Path, expected: str) -> bytes:
    content = path.read_bytes()
    actual = hashlib.md5(content, usedforsecurity=False).hexdigest()
    if actual != expected:
        raise ValueError(
            f"{path.name}: MD5 mismatch (expected {expected}, found {actual})"
        )
    return content


def verify_checksums(raw_dir: Path = RAW_DIR) -> dict[str, str]:
    expected = _expected_checksums()
    for name, digest in expected.items():
        _verified_bytes(raw_dir / name, digest)
    return expected


def _read_csv(
    path: Path,
    content: bytes,
    columns: tuple[str, str],
    expected_rows: int,
) -> pd.DataFrame:
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path.name}: expected UTF-8 text") from error

    reader = csv.reader(
        io.StringIO(decoded, newline=""), strict=True, quoting=csv.QUOTE_NOTNULL
    )
    try:
        header = next(reader, [])
        has_index = len(header) == len(columns) + 1 and header[0] in (
            None,
            "",
            "Unnamed: 0",
        )
        names = header[1:] if has_index else header
        if len(names) != len(columns) or set(names) != set(columns):
            raise ValueError(f"{path.name}: expected CSV columns {', '.join(columns)}")

        rows = []
        for offset, row in enumerate(reader):
            if len(row) != len(header):
                raise ValueError(
                    f"{path.name}: wrong field count at CSV line {reader.line_num}"
                )
            if has_index and row[0] != str(offset):
                raise ValueError(
                    f"{path.name}: invalid export index at CSV line {reader.line_num}"
                )
            rows.append(row[1:] if has_index else row)
    except csv.Error as error:
        raise ValueError(
            f"{path.name}: malformed CSV near line {reader.line_num}"
        ) from error

    if len(rows) != expected_rows:
        raise ValueError(
            f"{path.name}: expected {expected_rows} rows, found {len(rows)}"
        )

    frame = pd.DataFrame(rows, columns=names, dtype=object).reindex(
        columns=list(columns)
    )
    ids = frame["id"]
    if ids.isna().any() or ids.str.strip().eq("").any():
        raise ValueError(f"{path.name}: IDs must be nonempty")
    if not ids.is_unique:
        raise ValueError(f"{path.name}: IDs must be unique")
    return frame


def _load_csv_pair(
    features_path: Path, labels_path: Path, expected_rows: int, expected: dict[str, str]
) -> pd.DataFrame:
    features = _read_csv(
        features_path,
        _verified_bytes(features_path, expected[features_path.name]),
        ("id", "text"),
        expected_rows,
    )
    labels = _read_csv(
        labels_path,
        _verified_bytes(labels_path, expected[labels_path.name]),
        ("id", "category_truth"),
        expected_rows,
    )
    unknown_count = int((~labels["category_truth"].isin(list(ROUTES))).sum())
    if unknown_count:
        raise ValueError(
            f"{labels_path.name}: {unknown_count} rows have unknown category labels"
        )

    feature_ids = set(features["id"])
    label_ids = set(labels["id"])
    if feature_ids != label_ids:
        raise ValueError(
            f"Unmatched IDs in {features_path.name} and {labels_path.name}: "
            f"{len(feature_ids - label_ids)} only in features, "
            f"{len(label_ids - feature_ids)} only in labels"
        )
    return features.merge(labels, on="id", validate="one_to_one")


def load_csv_pair(
    features_path: Path, labels_path: Path, *, expected_rows: int
) -> pd.DataFrame:
    return _load_csv_pair(
        features_path, labels_path, expected_rows, _expected_checksums()
    )


def load_training_inputs(
    raw_dir: Path = RAW_DIR,
) -> tuple[pd.DataFrame, dict[str, str]]:
    features, labels = _TRAINING_FILES
    expected = _expected_checksums()
    checksums = {name: expected[name] for name in _TRAINING_FILES}
    tickets = _load_csv_pair(
        raw_dir / features, raw_dir / labels, _TRAINING_ROWS, checksums
    )
    return tickets, checksums


def load_training_data(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return load_training_inputs(raw_dir)[0]


def clean_text(text: str) -> str:
    return text.strip()


def vectorizer_text(text: str) -> str:
    return clean_text(text).lower()


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def prepare_training_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cleaned = raw.reset_index(drop=True).copy()
    missing = cleaned["text"].isna()
    cleaned["text"] = cleaned["text"].fillna("").map(clean_text)
    keys = cleaned["text"].map(normalize_text)
    nonblank = keys.ne("")

    audit = cleaned[["id", "category_truth"]].copy()
    audit["normalized_text_sha256"] = keys.map(
        lambda key: hashlib.sha256(key.encode("utf-8")).hexdigest() if key else None
    )
    audit["retained_id"] = pd.Series(None, index=audit.index, dtype=object)
    audit["exclusion_reason"] = pd.Series(None, index=audit.index, dtype=object)
    audit.loc[missing, "exclusion_reason"] = "missing_description"
    audit.loc[~missing & ~nonblank, "exclusion_reason"] = "blank_description"

    candidates = cleaned.loc[nonblank].assign(normalized_text=keys[nonblank])
    label_counts = candidates.groupby("normalized_text", sort=False)["category_truth"]
    conflicting = label_counts.transform("nunique").gt(1)
    audit.loc[candidates.index[conflicting], "exclusion_reason"] = "conflicting_labels"

    eligible = candidates.loc[~conflicting]
    retained_id = eligible.groupby("normalized_text", sort=False)["id"].transform(
        "first"
    )
    audit.loc[eligible.index, "retained_id"] = retained_id
    duplicates = eligible["id"].ne(retained_id)
    audit.loc[eligible.index[duplicates], "exclusion_reason"] = "duplicate_description"
    return cleaned.loc[eligible.index[~duplicates]].reset_index(drop=True), audit


def require_training_support(tickets: pd.DataFrame) -> None:
    counts = (
        tickets["category_truth"].value_counts().reindex(list(ROUTES), fill_value=0)
    )
    deficient = counts[counts.lt(2)]
    if not deficient.empty:
        details = ", ".join(f"{label}={count}" for label, count in deficient.items())
        raise ValueError(
            f"Data review required: fewer than two training descriptions ({details})"
        )
