# Triage

Triage is a local IT service-desk prototype for one trusted operator on one laptop. It classifies tickets into seven categories, suggests a support team, and sends uncertain tickets to human review.

## Local setup

Use Git and standard 64-bit CPython **3.14.10** with SQLite. The verified environment uses macOS 27.2.1 on arm64 with SQLite 3.53.4. [CPython 3.14.10 release](https://www.python.org/downloads/release/python-31410/)

Create and activate the environment from the repository root.

```sh
python3.14 -m venv --without-scm-ignore-files .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

In Windows PowerShell, create the environment with `py -3.14 -m venv --without-scm-ignore-files .venv` and activate it with `.\.venv\Scripts\Activate.ps1`.

## Run the shipped release

The app runs offline with the checked-in `demo-v1` bundle. Launch it from the repository root with the environment active.

```sh
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open the app in your browser. [Triage on localhost](http://127.0.0.1:8501)

Use fictional or sanitized descriptions. The first Submit or Review/History visit creates the local database at `var/tickets.sqlite3`. The app provides a Git recovery command for an unavailable model. For a damaged database, keep the existing file and restore a known-good backup at that path.

### Walk through a correction

1. In **Submit**, enter `Seit dem Update geht es nicht mehr.` from the fictional case `REV-02`. The frozen model estimates **General Support** at **50.18%** and auto-routes the ticket to **IT Service Desk**.
2. Open the ticket in **Review/History**. Suppose the operator confirms a software failure. Select **Software** and save the review. The current assignment becomes **Application Support**.
3. Stop Streamlit with Ctrl+C and run the launch command again. Open the same ticket in **Review/History** to see the original prediction, current assignment, and saved review.
4. Open **Model Performance**. Switch between **Official test** and **Unseen text** to see the two denominators, per-category metrics, and the official confusion matrix. [Fictional cases](tests/original_cases.csv)

## Run the tests

With the environment active, run the regression suite from the repository root.

```sh
python -m unittest discover -s tests
```

## Architecture

- Training compares a most-frequent baseline, Multinomial Naive Bayes, and logistic regression on shared stratified folds. Each fold fits its own character 3–5-gram TF-IDF vocabulary. The chosen pipeline is refit on the eligible training set and frozen with its routing policy. [Training](triage/train.py)
- At submission, the app validates the release and converts ticket text to TF-IDF features, class scores, a suggested team, and a routing decision. Auto-routing requires a known feature, a unique top class, and an unrounded score at or above the cutoff. A supported prediction below cutoff keeps its suggestion and goes to review unassigned. Ties and zero-feature inputs leave both fields empty. [Prediction](triage/predict.py) · [Routing map](triage/routing.py)
- SQLite stores the initial decision and appends each review. The latest review gives the current assignment, using the team map from the ticket's original model run. The dashboard reads the frozen evaluation files. [Ticket store](triage/store.py) · [Evaluation](triage/evaluate.py)

## Reproduce training

Use a clean checkout and a fresh environment from the setup above. Download the four CSVs from Leonardo Santiago Benitez Pereira's _Classification of IT Support Tickets_, Zenodo v2, CC BY 4.0, into `data/raw/`. [Dataset record](https://doi.org/10.5281/zenodo.7648117) · [Data preparation and checksums](data/README.md) · [Training EDA](notebooks/eda.ipynb)

```sh
python -c "from triage.data import verify_checksums; print(verify_checksums())"
python -m triage.train --run-id repro-demo-v1
```

Choose an unused run ID for each repetition. After training, follow the model report to compare the new pipeline with `demo-v1` on the fixed fictional cases. Reserve the official test pair for evaluating a frozen release. [Reproduction procedure and results](artifacts/demo-v1/model_report.md#clean-checkout-reproduction)

For a source copy with an empty `artifacts/` directory, use these commands after verifying the CSVs to create the app's initial `demo-v1` bundle. Training and evaluation protect existing run outputs.

```sh
python -m triage.train --run-id demo-v1
python -m triage.evaluate --run-id demo-v1
```

## Frozen results

Logistic regression won with mean validation macro F1 of **0.4996** over two stratified folds. The dummy baseline scored **0.0760** and Multinomial Naive Bayes scored **0.3253**. Cutoff selection aimed for the highest coverage with at least 90% accepted accuracy on at least 30 held-out tickets. The frozen **0.50** cutoff routed 406 validation tickets, with 367 correct assignments (90.39% accepted accuracy).

| Split         | Evaluable | Classifier accuracy | Macro F1 | Weighted F1 |  Auto-routed | Accepted accuracy | Sent to review |
| ------------- | --------: | ------------------: | -------: | ----------: | -----------: | ----------------: | -------------: |
| Official test |       657 |              70.62% |   0.5922 |      0.6670 | 377 (57.38%) |            90.19% |   280 (42.62%) |
| Unseen text   |       530 |              75.28% |   0.5933 |      0.7385 | 316 (59.62%) |            88.61% |   214 (40.38%) |

Accepted accuracy measures correct category assignments among auto-routed tickets. The unseen subset excludes 127 normalized text matches to training. The 42 fictional cases were fixed before model selection. The classifier matched **10 of 35** clear cases, and the policy deferred **6 of 7** review-preferred cases. [Model report and per-class results](artifacts/demo-v1/model_report.md)

An observed error was official test ID `6336`. Its source category was Active Directory, and the model predicted General Support at **86.93%**, routing it to IT Service Desk. The training set contained only two distinct End of Life descriptions, and official End of Life recall was zero. These results come from one service desk, where similar templates and uneven category support limit how well the results generalize. [Frozen test audit](artifacts/demo-v1/test_audit.csv)

## License

Triage's original source code and documentation are available under the [MIT License](LICENSE).

The source dataset is available under CC BY 4.0. [Dataset attribution](data/README.md)
