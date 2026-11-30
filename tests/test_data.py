import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from triage import data


class CsvInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.features = self.root / "X_train.csv"
        self.labels = self.root / "y_train.csv"
        self.checksums = self.root / "checksums.json"
        self.features.write_text(
            ',id,text\n0,001,"Printer, jammed\nafter reboot"\n'
            "1,010,VPN unavailable\n2,100,Retire lab device\n",
            encoding="utf-8",
        )
        self.labels.write_text(
            "Unnamed: 0,id,category_truth\n"
            "0,100,EOL\n1,001,Computer-Services\n2,010,Support general\n",
            encoding="utf-8",
        )
        (self.root / "X_test.csv").write_text(
            "id,text\n900,Shared folder request\n", encoding="utf-8"
        )
        (self.root / "y_test.csv").write_text(
            "id,category_truth\n900,Fileservice\n", encoding="utf-8"
        )
        self.expected_checksums = self.freeze_checksums()
        self.enterContext(patch.object(data, "_CHECKSUMS_PATH", self.checksums))

    def freeze_checksums(self) -> dict[str, str]:
        digests = {
            path.name: hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
            for path in self.root.glob("*.csv")
        }
        self.checksums.write_text(json.dumps(digests), encoding="utf-8")
        return digests

    def load_pair(self, rows: int = 3) -> pd.DataFrame:
        return data.load_csv_pair(self.features, self.labels, expected_rows=rows)

    def test_joins_shuffled_labels_by_string_id_and_preserves_multiline_text(
        self,
    ) -> None:
        tickets = self.load_pair()
        self.assertEqual(list(tickets.columns), ["id", "text", "category_truth"])
        self.assertEqual(tickets["id"].tolist(), ["001", "010", "100"])
        self.assertEqual(
            tickets["category_truth"].tolist(),
            ["Computer-Services", "Support general", "EOL"],
        )
        self.assertEqual(tickets.loc[0, "text"], "Printer, jammed\nafter reboot")

    def test_verifies_every_checksum_and_rejects_changed_bytes(self) -> None:
        self.assertEqual(data.verify_checksums(self.root), self.expected_checksums)
        (self.root / "y_test.csv").write_text(
            "id,category_truth\n900,Software\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "y_test.csv: MD5 mismatch"):
            data.verify_checksums(self.root)
        self.features.write_text("id,text\n001,Modified\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "X_train.csv: MD5 mismatch"):
            self.load_pair()

    def test_rejects_unmatched_ids_and_unknown_labels(self) -> None:
        for ticket_id, label, error in (
            ("777", "Computer-Services", "Unmatched IDs.*1 only in features"),
            ("001", "Other", "1 rows have unknown category labels"),
        ):
            with self.subTest(ticket_id=ticket_id, label=label):
                self.labels.write_text(
                    f"id,category_truth\n{ticket_id},{label}\n"
                    "010,Support general\n100,EOL\n",
                    encoding="utf-8",
                )
                self.freeze_checksums()
                with self.assertRaisesRegex(ValueError, error):
                    self.load_pair()

    def test_rejects_blank_and_duplicate_ids(self) -> None:
        for ticket_id, error in (("  ", "nonempty"), ("010", "unique")):
            with self.subTest(ticket_id=ticket_id):
                self.labels.write_text(
                    f"id,category_truth\n{ticket_id},Software\n"
                    "010,Support general\n100,EOL\n",
                    encoding="utf-8",
                )
                self.freeze_checksums()
                with self.assertRaisesRegex(ValueError, f"IDs must be {error}"):
                    self.load_pair()

    def test_rejects_wrong_row_count_and_unverified_export_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "expected 4 rows, found 3"):
            self.load_pair(rows=4)
        self.features.write_text(
            ",id,text\n7,001,Printer jam\n1,010,VPN down\n2,100,Retire device\n",
            encoding="utf-8",
        )
        self.freeze_checksums()
        with self.assertRaisesRegex(ValueError, "invalid export index"):
            self.load_pair()


class TrainingPreparationTests(unittest.TestCase):
    def test_accounts_for_duplicates_conflicts_blank_and_missing_text(self) -> None:
        raw = pd.DataFrame(
            [
                ("keep", "  Cafe\u0301 SMB\nlogin  ", "Fileservice"),
                ("duplicate", "CAFÉ  smb  Login", "Fileservice"),
                ("conflict-a", "Shared drive", "Fileservice"),
                ("conflict-b", " shared\tDRIVE ", "Software"),
                ("blank", " \t\n ", "O365"),
                ("missing", None, "O365"),
                ("other", "VPN setup", "Support general"),
            ],
            columns=["id", "text", "category_truth"],
        )

        training, audit = data.prepare_training_data(raw)

        self.assertEqual(training["id"].tolist(), ["keep", "other"])
        self.assertEqual(training.loc[0, "text"], "Cafe\u0301 SMB\nlogin")
        self.assertEqual(audit["id"].tolist(), raw["id"].tolist())
        audit = audit.set_index("id")
        self.assertEqual(
            audit["exclusion_reason"].dropna().to_dict(),
            {
                "duplicate": "duplicate_description",
                "conflict-a": "conflicting_labels",
                "conflict-b": "conflicting_labels",
                "blank": "blank_description",
                "missing": "missing_description",
            },
        )
        self.assertEqual(
            audit["retained_id"].dropna().to_dict(),
            {"keep": "keep", "duplicate": "keep", "other": "other"},
        )
        self.assertEqual(
            audit["normalized_text_sha256"].dropna().index.tolist(),
            ["keep", "duplicate", "conflict-a", "conflict-b", "other"],
        )
        for ids, normalized in (
            (["keep", "duplicate"], "café smb login"),
            (["conflict-a", "conflict-b"], "shared drive"),
        ):
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            self.assertEqual(
                audit.loc[ids, "normalized_text_sha256"].tolist(), [digest] * 2
            )
