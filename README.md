# Network Intrusion Detection & Multi-Class Attack Classification

A machine-learning Network Intrusion Detection System (NIDS) built on the **NSL-KDD** dataset. It classifies network traffic into five categories — **Normal, DoS, Probe, R2L, U2R** — using a `RandomForestClassifier` with `class_weight='balanced'` to handle severe class imbalance, and exposes predictions through an interactive Streamlit dashboard.

## Project Structure

```
Network_Intrusion_Detection/
├── dataset/nslkdd/            # NSL-KDD dataset (KDDTrain+, KDDTest+, KDDTest-21, 20Percent; .txt + .arff)
├── notebooks/                 # Exploratory analysis & modeling notebook (ML/DL) — not required to run
├── results/                   # Trained models, evaluation metrics, charts
├── src/
│   ├── __init__.py            # Package marker
│   ├── config.py              # Paths, feature schema, label definitions + 5-class taxonomy
│   ├── data.py                # Binary & multi-class loading, cleaning, preprocessor
│   ├── evaluate.py            # Metrics + binary/multi-class plots & reports
│   ├── train.py               # Binary DT/RF training + multi-class RF training (--multiclass)
│   └── app.py                 # Streamlit dashboard
├── .gitignore                 # ignores .venv/, __pycache__/, .vscode/, .mcp.json, notebooks/
├── .vscode/launch.json        # Python debug configs
├── .mcp.json                  # Algolia MCP config (left alone)
└── requirements.txt           # Lightweight runtime deps (no tensorflow)
```

## Architecture

1. **Data loading & cleaning** (`src/config.py`, `src/data.py`)
   - Reads NSL-KDD `.txt` files (no header) using the 42-column schema.
   - Drops the `difficulty` column to prevent label leakage.
   - Coerces numerics, strips categoricals, drops NaN/Inf rows.
   - Maps raw NSL-KDD labels to 5 attack categories (`config.py`):
     - **Normal** — `normal`
     - **DoS** — `back`, `land`, `pod`, `neptune`, `smurf`, `teardrop`
     - **Probe** — `ipsweep`, `nmap`, `portsweep`, `satan`
     - **R2L** — `ftp_write`, `guess_passwd`, `imap`, `multihop`, `phf`, `spy`, `warezclient`, `warezmaster`
     - **U2R** — `buffer_overflow`, `loadmodule`, `perl`, `rootkit`

2. **Preprocessing** — `OneHotEncoder(handle_unknown="ignore")` for
   `protocol_type`, `service`, `flag`; passthrough for the 38 numeric features.
   Wrapped in a `scikit-learn Pipeline` together with the classifier.

3. **Model** (`src/train.py --multiclass`)
   - `RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1)`
   - `class_weight='balanced'` counteracts the imbalance (Normal & DoS dominate;
     rare attacks like U2R are still learned).
   - Trained on `KDDTrain+.txt`, evaluated on `KDDTest+.txt` (plus `KDDTest-21`
     sanity check when present).
   - Persisted (preprocessor + classifier) to `results/multiclass_rf_model.joblib`.

4. **Dashboard** (`src/app.py`)
   - Streamlit app with relative paths (portable to Linux / Streamlit Community Cloud).
   - Single-packet testing: sample KDDTest+ presets per class OR manual feature inputs.
   - Batch CSV upload with downloadable predictions.
   - Shows alert status (Safe / Intrusion Detected), exact attack class, confidence %,
     class probabilities, and a recommended network control / mitigation action.
   - Evaluation Results tab shows the saved confusion matrix, feature-importance chart,
     and per-class metrics table.

## Recommended Controls (per category)

| Category | Control | Mitigation action |
|----------|---------|-------------------|
| Normal | Monitor | No action required |
| DoS | Rate-limit / drop flood packets | Rate-limit source IP; drop flood/SYN packets at firewall |
| Probe | Block source IP on firewall | Block scanning source IP; close unused ports |
| R2L | Rotate credentials + enforce MFA | Rotate credentials, enforce MFA and account lockout |
| U2R | Isolate host + revoke privileges | Isolate affected host, revoke privileges, patch vulnerability |

## Evaluation Results (Multi-Class Random Forest)

Trained on `KDDTrain+.txt` (125,973 rows), evaluated on `KDDTest+.txt` (22,544 rows).

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| Normal | 0.6451 | 0.9720 | 0.7755 | 9,711 |
| DoS | 0.9510 | 0.9847 | 0.9676 | 5,741 |
| Probe | 0.5815 | 1.0000 | 0.7354 | 1,106 |
| R2L | 0.8868 | 0.0214 | 0.0417 | 2,199 |
| U2R | 0.6154 | 0.0021 | 0.0042 | 3,787 |

- **Accuracy:** 0.7209
- **F1 (macro):** 0.5049
- **F1 (weighted):** 0.6213
- **Train time:** ~3.6s

> The NSL-KDD test set has a different class distribution than train (notably U2R far more common in test), which depresses recall for rare classes — a known characteristic of this benchmark split.

Artifacts in `results/`:
- `multiclass_rf_model.joblib` — trained pipeline (preprocessor + model)
- `multiclass_confusion_matrix.png` — confusion-matrix heatmap
- `multiclass_top_features.png` — top feature importances
- `multiclass_metrics.json` — full metrics JSON
- `multiclass_metrics.csv` — per-class metrics CSV
- `evaluation_report_multiclass.md` — full markdown report

## Installation

Create and activate the virtual environment, then install dependencies:

```powershell
# From the project root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` is kept lightweight for Streamlit Community Cloud deployment
(`streamlit`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `joblib`).
No `tensorflow` is required by the app.

## Commands

### 1. Train the multi-class model
```powershell
.\.venv\Scripts\python.exe -m src.train --multiclass
```
Trains `RandomForestClassifier(class_weight='balanced')`, saves the model to
`results/multiclass_rf_model.joblib`, and writes the report, confusion matrix,
feature-importance chart, and metrics to `results/`.

### 2. (Optional) Train the original binary pipeline
```powershell
.\.venv\Scripts\python.exe -m src.train
```
Trains Decision Tree + Random Forest for binary BENIGN vs. ATTACK detection.

### 3. Run the Streamlit dashboard
```powershell
.\.venv\Scripts\streamlit.exe run src/app.py
```
Then open `http://localhost:8501`.

## Streamlit Community Cloud Deployment

1. Push `src/`, `results/`, `dataset/nslkdd/KDDTest+.txt`, `requirements.txt` to GitHub.
2. `.gitignore` excludes `.venv/`, `__pycache__/`, `.vscode/`, `.mcp.json`, `notebooks/`.
3. In Streamlit Community Cloud, set the main file path to `src/app.py`.
4. `requirements.txt` contains only lightweight packages (no `tensorflow`), so it
   installs quickly on the cloud Linux runner. Paths in `src/app.py` are relative
   (`pathlib.Path` resolved from the app file), so they work on Linux.

## Notes

- Leave `.mcp.json` alone — it holds the Algolia MCP server configuration.
- `.venv/` is local and is not committed.
- `results/` contains generated artifacts; regenerate by re-running `train.py --multiclass`.
- The exploratory notebook (`notebooks/`) additionally covers Logistic Regression,
  KNN, Naive Bayes, SVM, Decision Tree, Random Forest, XGBoost, PCA, and a Keras DNN.
