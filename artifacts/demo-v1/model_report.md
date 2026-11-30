# Triage evaluation for demo-v1

Frozen classifier LogisticRegression. [Manifest](manifest.json) · [Machine-readable metrics](metrics.json)

## Training validation

Compared 950 training tickets over 2 stratified folds with seed 42.

| Candidate          | Mean macro F1 | Fold standard deviation | Selection  |
| ------------------ | ------------: | ----------------------: | ---------- |
| DummyClassifier    |        0.0760 |                  0.0000 | Comparison |
| MultinomialNB      |        0.3253 |                  0.0005 | Comparison |
| LogisticRegression |        0.4996 |                  0.0066 | Selected   |

**Frozen policy** · Cutoff 0.50. Validation auto-routed 406/950 tickets, with 367 correct assignments (90.39% accepted accuracy).

The full comparison, cutoff sweep and validation errors are retained. [Validation results](validation.json)

## Official test and unseen text

The official split contained 657 IDs. 657 were evaluable and 0 were excluded. Training overlap affected 0 IDs and 127 normalized descriptions.

The unseen subset contains 530 evaluable tickets whose normalized text is absent from all nonblank training descriptions, including text quarantined for conflicting labels. [Row-level audit](test_audit.csv) · [Data provenance](../../data/README.md)

| Split         | Evaluated | Accuracy | Macro F1 | Weighted F1 |
| ------------- | --------: | -------: | -------: | ----------: |
| Official test |       657 |   70.62% |   0.5922 |      0.6670 |
| Unseen text   |       530 |   75.28% |   0.5933 |      0.7385 |

Classifier results include every evaluable row. Undefined class precision, recall and F1 are reported as zero. Macro F1 weights all seven labels equally.

![Test confusion matrix, actual by predicted](confusion_matrix.png)

## Review workload

| Split         | Auto-routed | Coverage | Correct assignments | Accepted accuracy |       Review |
| ------------- | ----------: | -------: | ------------------: | ----------------: | -----------: |
| Official test |         377 |   57.38% |                 340 |            90.19% | 280 (42.62%) |
| Unseen text   |         316 |   59.62% |                 280 |            88.61% | 214 (40.38%) |

### Official test by true class

**Zero-support classes** · None.

| Class             | Support | Precision | Recall |     F1 | Accepted | Coverage |
| ----------------- | ------: | --------: | -----: | -----: | -------: | -------: |
| Fileservice       |     138 |    0.9773 | 0.9348 | 0.9556 |      119 |   86.23% |
| Support general   |     221 |    0.5573 | 0.9683 | 0.7074 |      176 |   79.64% |
| Software          |      58 |    0.7250 | 0.5000 | 0.5918 |       12 |   20.69% |
| O365              |      92 |    0.8947 | 0.5543 | 0.6846 |       38 |   41.30% |
| Active Directory  |      49 |    0.8667 | 0.2653 | 0.4062 |       17 |   34.69% |
| Computer-Services |      41 |    0.9655 | 0.6829 | 0.8000 |       15 |   36.59% |
| EOL               |      58 |    0.0000 | 0.0000 | 0.0000 |        0 |    0.00% |

### Unseen text by true class

**Zero-support classes** · EOL.

| Class             | Support | Precision | Recall |     F1 | Accepted |       Coverage |
| ----------------- | ------: | --------: | -----: | -----: | -------: | -------------: |
| Fileservice       |     117 |    0.9730 | 0.9231 | 0.9474 |       98 |         83.76% |
| Support general   |     184 |    0.6189 | 0.9620 | 0.7532 |      143 |         77.72% |
| Software          |      58 |    0.7436 | 0.5000 | 0.5979 |       12 |         20.69% |
| O365              |      87 |    0.8846 | 0.5287 | 0.6619 |       33 |         37.93% |
| Active Directory  |      43 |    0.8462 | 0.2558 | 0.3929 |       15 |         34.88% |
| Computer-Services |      41 |    0.9655 | 0.6829 | 0.8000 |       15 |         36.59% |
| EOL               |       0 |    0.0000 | 0.0000 | 0.0000 |        0 | Not applicable |

## Independent fictional cases

Clear-case classifier accuracy was 10/35 (28.57%). 6/7 review-preferred cases were deferred. [Observed case results](original_case_results.csv) · [Fixed expectations](../../tests/original_cases.csv)

## Observed errors and limitations

In the official test, `6336` had source label Active Directory and was classified as Support general at 86.93%. It was assigned to IT Service Desk.

In the clear fictional cases, `MS-01` had source label O365 and was classified as Support general at 49.10%. It was deferred for review.

The 90% accepted-accuracy target applies to aggregate routing on the training folds. The unseen-text subset achieved 88.61%. The training set contained only two distinct EOL descriptions, and official EOL recall was zero. All 58 official EOL descriptions matched normalized training text, leaving the unseen subset with zero EOL support. Similar templates can persist after exact-match filtering. The dataset covers one service desk, which limits evidence for performance at other desks.

## Clean-checkout reproduction

A clean checkout of commit `3261446` ran on macOS 27.2.1 arm64 with CPython 3.14.10 and SQLite 3.53.4. Pip 26.3 installed the 117 dependencies from cached wheels into a fresh virtual environment. Its `pip freeze` output matched the checked-in requirements, and all four Zenodo v2 CSV checksums matched. [Frozen dependencies](../../requirements.txt) · [Data checksums](../../data/checksums.json)

Training under `repro-demo-v1` selected `LogisticRegression` with the same 0.50 cutoff, two stratified folds, and seed 42. The training audit, candidate fold macro F1 scores, and held-out routing counts matched `demo-v1`. The published test tables come from the frozen `demo-v1` evaluation.

The two pipelines agreed on the classifier labels, known-feature counts, and routing decisions for all 42 fixed fictional descriptions. All 294 class probabilities matched exactly. The comparison used `rtol=1e-10` and `atol=1e-12`, with a maximum absolute difference of **0**. The rebuilt predictions also matched the recorded fictional-case results. To repeat the comparison, load both releases with `load_release`, score the fixed descriptions with `score_texts`, align probabilities by the manifest's label order, and compare them at those tolerances. [Prediction functions](../../triage/predict.py) · [Fixed cases](../../tests/original_cases.csv)

In the live demo, `REV-02` auto-routed to IT Service Desk at 50.18%. A review selected Software and assigned Application Support. After a Streamlit process restart, the temporary database retained the original prediction and the saved review. The dashboard showed 657 official tickets, 530 unseen-text tickets, and the official confusion matrix. The clean environment passed all 45 automated tests.
