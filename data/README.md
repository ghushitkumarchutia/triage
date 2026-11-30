# Triage dataset

Leonardo Santiago Benitez Pereira, _Classification of IT Support Tickets_, Zenodo v2, DOI `10.5281/zenodo.7648117`, licensed under CC BY 4.0. The author reports anonymizing the descriptions in this multilingual corpus. [Original record and published MD5 digests](https://doi.org/10.5281/zenodo.7648117) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Download and verify

Download `X_train.csv`, `y_train.csv`, `X_test.csv`, and `y_test.csv` from the versioned record into the ignored `data/raw/` directory. Run this command from the repository root with the project environment active.

```sh
python -c "from triage.data import verify_checksums; print(verify_checksums())"
```

The four digests are recorded in [checksums.json](checksums.json). If a file is missing or fails verification, record the reported reason and replace it with the original download. Reserve the test pair for evaluating a frozen release. The `demo-v1` evaluation accounts for all 657 official IDs. [Published test audit](../artifacts/demo-v1/test_audit.csv)

## Training preparation

- Read UTF-8 CSV records with IDs preserved as strings. Reject missing or duplicate IDs, unequal ID sets, unknown categories, malformed records, and incorrect row counts. The training CSVs have no export-index columns. A leading unnamed export index is discarded only after confirming its zero-based sequence.
- Trim surrounding whitespace. The screen of training descriptions, including short and long examples from every category, found no clear post-routing field to remove. Preserve accents, negation, technical identifiers, product names, and redaction tags.
- Build duplicate keys using NFC normalization, case folding, and whitespace collapse. Preserve the cleaned text for future model input. Quarantine missing or blank descriptions and every row in a group with conflicting labels. For a same-label group, keep the first feature CSV row.
- Keep an audit entry per source ID with its label, normalized-text SHA-256 digest when present, retained ID when applicable, and exclusion reason. The hashes also identify overlapping text in later evaluation.

The 1,572 training rows had zero missing and zero blank descriptions. The loader kept **950** rows, removed **619** excess rows across **57** same-label groups, and quarantined **three** rows in **one** conflicting group. EOL went from 45 raw rows to **two distinct descriptions**. Each category meets the minimum of two. The 2-fold validation limit follows from these counts. Repeated and similar templates remain a limitation. [Training EDA and per-category counts](../notebooks/eda.ipynb)
