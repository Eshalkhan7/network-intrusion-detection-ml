# Network Intrusion Detection Using Machine Learning

CS-451 Artificial Intelligence, Track A (R&D)
Team: Eman Rukhsar (4664, team lead), Eshal Khan (4695), Malaika Amir (4643)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eshalkhan7/network-intrusion-detection-ml/blob/main/notebooks/NIDS_CICIDS2017_Colab.ipynb)

**Documents**
- Final project report: [`docs/NIDS_Final_Report.pdf`](docs/NIDS_Final_Report.pdf) ([Word](docs/NIDS_Final_Report.docx))
- Research paper (IEEE format): [`docs/NIDS_Research_Paper_IEEE.pdf`](docs/NIDS_Research_Paper_IEEE.pdf) ([Word](docs/NIDS_Research_Paper_IEEE.docx))docs/Research_Paper_IEEE.docx))
- Colab notebook: [`notebooks/NIDS_CICIDS2017_Colab.ipynb`](notebooks/NIDS_CICIDS2017_Colab.ipynb)
- Live app: _add the Streamlit Community Cloud URL here after deployment_

**Research question:** Which machine learning algorithm is most effective at identifying
malicious network traffic while keeping false alarms low?

**Hypothesis (from the proposal):** Random Forest will achieve a higher malicious-class
F1-score and a lower false-positive rate than Logistic Regression and Decision Tree on the
same dataset and split.

The task is binary classification of CICIDS2017 network flows: 0 = BENIGN, 1 = MALICIOUS
(every attack type is grouped into the malicious class).

## Results on the held-out test set (mean ± std over seeds 42, 123, 2026)

Each seed re-splits the data (stratified 70/15/15) and retrains every model with the
hyperparameters chosen on the seed-42 validation set. Test set: about 378,355 flows per seed.

| Model | Accuracy | Precision | Recall | F1 | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy (always BENIGN) | 0.8312 ± 0.0000 | 0 | 0 | 0 | 0% |
| Logistic Regression | 0.9569 ± 0.0006 | 0.8817 ± 0.0013 | 0.8601 ± 0.0025 | 0.8708 ± 0.0019 | 2.344 ± 0.023% |
| Decision Tree | 0.9989 ± 0.0001 | 0.9958 ± 0.0004 | 0.9980 ± 0.0002 | 0.9969 ± 0.0003 | 0.086 ± 0.008% |
| Random Forest | 0.9989 ± 0.0001 | 0.9948 ± 0.0005 | 0.9985 ± 0.0002 | 0.9966 ± 0.0002 | 0.106 ± 0.010% |

Precision, recall and F1 are for the malicious class. False-positive rate = benign flows
flagged as malicious / all benign flows. Per-seed numbers: `reports/experiments/seeds_per_run.csv`;
figure: `reports/figures/metric_comparison_seeds.png`. The seed-42 confusion matrices are
in `reports/test_metrics.csv` and `reports/figures/confusion_matrices_test.png`.

What the results show:

- **Baseline.** The dummy model reaches 83.12% accuracy while detecting no attacks, so
  accuracy alone is not a useful measure on this data.
- **Success targets** (recall >= 0.90 and F1 >= 0.90): met by Decision Tree and Random
  Forest in every seed; not met by Logistic Regression (recall 0.860, F1 0.871).
- **Hypothesis: not supported.** The Decision Tree has the higher F1 and the lower
  false-positive rate in all three seeds. Random Forest has the higher recall in all three
  seeds. The F1 gap (0.0003) is about one standard deviation, so the two are practically
  tied on F1; the FPR gap (0.086% vs 0.106%) is consistent.
- **Selected model.** Decision Tree, chosen by validation F1 before the test set was used
  (`models/decision_tree.joblib`).
- **These scores are optimistic.** When test traffic comes later in time than the training
  traffic (time-block split), recall drops by about 2 points for both trees and Bot traffic
  is not detected at all. When whole days are held out, unseen attack types are missed.
  See the experiments section below.

## Experiments (Track A)

Full write-up with every table: **`reports/EXPERIMENTS.md`**.

| Experiment | What was done | Main result |
| --- | --- | --- |
| Seeds | 3 seeds (42, 123, 2026), same hyperparameters | Ranking stable; largest F1 std 0.0019 |
| Ablation: packet-length group | 16 per-packet size features removed | Trees unchanged (F1 -0.0003 / +0.0001) although the group holds about 60% of their importance; LR F1 -0.032 |
| Ablation: Destination Port | port removed | Random Forest recall -0.0017 (it uses port 8080 as a Bot shortcut); LR F1 +0.0075 |
| Leakage: data checks | identical and near-identical flows across splits | 161 test flows have an identical training flow with the opposite label; 64.6% of test flows have a near-copy in training |
| Leakage: time-block split | train on the earlier 70% of each session and label, test on the last 15% | Recall DT 0.998 -> 0.978, RF 0.9985 -> 0.975; Bot detection 75-88% -> 0% |
| Leakage: day hold-out | train Monday–Thursday, test Friday | F1 on Friday 0.998 -> 0.54 (DT), 0.18 (RF); unseen PortScan and Bot almost all missed; benign FPR stays at or below 0.1% |
| Error analysis | causes of all 421 Decision Tree test errors | 170 false positives (40% of errors) are probably mislabelled scan flows; 88 errors have an identical opposite-label flow in training |
- **Overfitting.** Training and validation scores are close for every model (largest F1
  gap about 0.001: Random Forest 0.9975 train vs 0.9965 validation), so there is no sign of
  strong overfitting. See `reports/train_val_metrics.csv`.
- **Per attack type** (`reports/figures/per_attack_detection_test.png`). Logistic
  Regression detects almost none of the web attacks, SSH-Patator or Infiltration flows.
  For both tree models, Bot is the hardest attack type. Infiltration (5 test flows), SQL
  Injection (3) and Heartbleed (1) are too rare for their percentages to mean much.
- **Errors of the selected model** (seed 42: 421 of 378,355 test flows): 288 benign flows
  flagged as attacks, 74 Bot flows missed, 20 DoS Hulk, 9 PortScan, the rest scattered.
  Causes, examples and figures: `reports/error_analysis/` and section 4 of
  `reports/EXPERIMENTS.md`.
- **Port 8080 trade-off** (seed 42). 67.6% of Bot test flows go to destination port 8080. Random
  Forest catches more Bot traffic, but 97 of its 350 false alarms are benign port-8080
  flows (Decision Tree: 35 of 288). It appears to lean on the port number, which helps
  Bot recall and costs false alarms.

## Hyperparameters chosen on the validation set

Each setting was trained on the training set and scored on the validation set. The one
with the highest validation F1 was kept (lower FPR breaks ties). All results are in
`reports/tuning_results.csv`.

| Model | Grid searched | Selected |
| --- | --- | --- |
| Logistic Regression (median imputer + StandardScaler) | C in {0.1, 1, 10}; class_weight in {None, balanced} | C = 10, class_weight = None |
| Decision Tree (median imputer) | max_depth in {10, 20, None}; class_weight in {None, balanced} | max_depth = 20, class_weight = None |
| Random Forest, 100 trees (median imputer) | max_depth in {20, None}; class_weight in {None, balanced_subsample} | max_depth = 20, class_weight = balanced_subsample |

Notes for the report:
- Logistic Regression's best C is at the edge of the grid; a larger C might help a little.
- `class_weight="balanced"` raised the false-positive rate for Logistic Regression
  (from 2.3-2.5% to 6.6-7.1% on validation) and lowered F1.
- For Random Forest, the setting without class weights had almost the same validation F1
  (0.9964 vs 0.9965) and half the false-positive rate (0.056% vs 0.109%). If the
  false-positive rate is the priority, that setting is the better choice.

## Most important features

Random Forest (impurity importance): Max Packet Length, Packet Length Std, Packet Length
Variance, Average Packet Size, Avg Bwd Segment Size. The Decision Tree leans heavily on
Bwd Packet Length Std (52% of its total importance). Full lists:
`reports/feature_importance_*.csv`, `reports/coefficients_logistic_regression.csv`.

## Web application (Streamlit)

`app.py` is a Streamlit app that classifies uploaded network flow records with the saved
Decision Tree (`models/decision_tree.joblib`, the model selected on validation F1).

Live app: _add the Streamlit Community Cloud URL here after deployment_

**What it does**
- Upload a CSV of network flows, or click **Use the sample file** (1,000 flows from the
  held-out test split, `sample_data/sample_flows.csv`).
- Checks the columns against the model's 78 features (`models/model_info.json`), then
  predicts BENIGN or MALICIOUS for every row.
- Shows total, benign and malicious counts, a results table (row, Destination Port,
  prediction, P(malicious), plus Label / Flow ID / IP / Timestamp columns if the file has
  them) and a **Download predictions (CSV)** button.
- If the file has a Label column, it also shows how often the predictions agree with it.
  The label is never used for prediction.
- A "Where the attacks are" strip draws every record in file order (one bar per record up
  to 1,000 records, blocks of records above that), so clusters of attacks stand out.

**Design.** The theme is in `.streamlit/config.toml`: a navy sidebar, a light working area,
fibre-optic aqua for buttons and actions, and sage green / alert red used only for BENIGN /
MALICIOUS verdicts. Fonts are IBM Plex Sans and IBM Plex Sans Condensed, served from
`static/fonts/` (SIL Open Font License, see `static/fonts/OFL-LICENSE.txt`), so the app
makes no requests to outside font services.

**Input rules**
- A header row with all 78 feature names is required, spelled exactly as in
  `models/model_info.json` (case-sensitive). Surrounding spaces are ignored, so original
  CICIDS2017 CSV files (headers like `" Destination Port"`) work as they are.
- Column order does not matter; extra columns are ignored and listed.
- If any feature is missing, nothing is predicted and the missing names are listed, with a
  suggestion when a similar column name exists. **Download an empty CSV template** gives
  the exact header.
- Text that is not a number is rejected, with the line number. Empty cells, `NaN` and
  `Infinity` are treated as missing and filled with the training-set median by the model's
  own imputer, as during training.
- Empty files, binary files, broken CSV and files without a header row get an error message.

**Run and test locally** (from the project root)

```bash
pip install -r requirements.txt
streamlit run app.py                 # opens http://localhost:8501
pip install pytest
python -m pytest -q tests/           # 18 tests; one needs data/processed/test.parquet and is
                                     # skipped without it
```

With the sample file the app should show **1,000 total, 711 benign, 289 malicious**
records, and 98.90% agreement with the sample's Label column.

The app needs only `app.py`, `requirements.txt` and `models/`; `sample_data/` and
`reports/experiments/seeds_summary.csv` are optional. It never reads the CICIDS2017 dataset.

### Deploy on Streamlit Community Cloud (free)

1. **Push the project to GitHub.** `.gitignore` already leaves out `data/raw/` and
   `data/processed/`; the models (about 7.5 MB) and sample data are included. You need
   admin rights on the repository.
2. **Sign in** at https://share.streamlit.io: click **Continue to sign-in**, then
   **Continue with GitHub** (or Google / email), fill in your details and click **Continue**.
3. **Connect GitHub:** click **Workspaces** (top left), then **Connect GitHub account**, and
   **Authorize streamlit**. For a private repository, also go to your username (top
   left) > **Settings** > **Linked accounts** > **Source control** > **Connect here** >
   **Authorize streamlit**.
4. **Create the app:** click **Create app** (top right) > **Yup, I have an app**. Fill in:
   - Repository: `<your-username>/<your-repo>`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: optional custom subdomain, for example `cs451-nids`
5. Click **Advanced settings** and set **Python version** to **3.13**. The app was tested on
   3.13; Community Cloud defaults to 3.12. Click **Save**, then **Deploy**.
6. Wait for the build (usually a few minutes; the log is on the right). Open the app URL
   (`https://<subdomain>.streamlit.app` if you set one) in a private browser window, click
   **Use the sample file** and check for 1,000 / 711 / 289. Then add the URL to the
   "Live app" line above.

Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud

## Run in Google Colab

Click the **Open in Colab** badge at the top. The notebook clones this repository, installs
the libraries, checks the saved model on the sample file, loads CICIDS2017 from your Google
Drive (or an upload or a download link), cleans and splits it, and evaluates the models.
Retraining (about 30 minutes) and the Track A experiments (about 75 minutes) are optional
switches in the notebook; by default it uses the saved models and results.

## How to run the research pipeline

Python 3.12 or 3.13 (tested on 3.13.18).

```bash
pip install -r requirements.txt

# 1. Put the eight CICIDS2017 CSV files in data/raw/ (see data/README.md)
python src/data.py        # clean, binary labels, 70/15/15 split -> data/processed/
python src/train.py       # tune and train all models on train, select on validation -> models/
python src/evaluate.py    # final test-set evaluation, tables and figures -> reports/

# Track A experiments (use the saved hyperparameters; nothing is re-tuned)
python src/experiments.py            # seeds, ablations, leakage splits -> reports/experiments/
python src/leakage_checks.py         # data-level leakage checks
python src/error_analysis.py         # error analysis -> reports/error_analysis/
python src/summarize_experiments.py  # mean ± std tables and figures

# Predict on a new CSV of flows (same 78 feature columns)
python src/predict.py --input flows.csv --output predictions.csv
```

Training took about 31 minutes on a machine with 2 CPUs and about 7 GB RAM (Random Forest is most of it);
the experiments took about 75 minutes more.
The saved `.joblib` models need the same scikit-learn version as in `requirements.txt`
(1.9.1) to load.

## Method

- **Data:** 8 CICIDS2017 MachineLearningCVE CSV files, 2,830,743 flows x 78 features.
  Infinite values replaced with NaN, 308,381 exact duplicates removed, leaving 2,522,362
  flows (83.12% benign, 16.88% malicious). Details: `data/README.md`.
- **Split:** stratified 70 / 15 / 15 (1,765,653 / 378,354 / 378,355), stratified by the
  original attack label so every attack type is in all three sets. Duplicates are removed
  before splitting, so no identical flow is in both training and test.
- **No leakage from preprocessing:** the median imputer and the scaler are part of each
  model pipeline and are fitted on the training set only.
- **Test set never used for decisions:** hyperparameters and the selected model were
  chosen on the seed-42 validation set; all later experiments reuse those settings.
- **Reproducibility:** seeds 42, 123 and 2026 for the splits and models; seed 42 is the
  main split saved in `data/processed/`.

## Limitations

- **Random splits are optimistic.** Training and test flows come from the same capture
  sessions and attack runs. In the time-block split, recall fell by about 2 points and Bot
  traffic was not detected at all (`reports/EXPERIMENTS.md`, section 3).
- **Some labels are probably wrong.** About 170 benign-labelled flows in the Thursday
  infiltration file look like port-scan traffic, and 1,446 flows share identical features
  with a flow of the opposite label.
- **Rough spread.** Three seeds give only a rough standard deviation; the leakage splits
  were run once.
- **Known attacks only.** Attack types missing from training are not detected: trained
  on Monday–Thursday, the models catch under 0.5% of Friday's PortScan and Bot traffic.
- **Rare classes.** Rare attack types have very few test flows (Heartbleed 1, SQL
  Injection 3, Infiltration 5).
- **Web app input.** The app only accepts CICFlowMeter flow features (the 78 CICIDS2017
  columns). It cannot read raw packet captures (.pcap), and its scores only hold for
  traffic similar to CICIDS2017. Uploads are limited to Streamlit's default 200 MB per
  file.

## Model summary

- **Intended use:** coursework demonstration of benign vs malicious classification of
  CICIDS2017-style flow records. Not a production intrusion detection system.
- **Training data:** 1,765,653 CICIDS2017 flows (2017 CIC test-bed traffic).
- **Metrics:** see the results table above.
- **Known limits:** see Limitations.

## Repository layout

```
app.py                       Streamlit web app (uses models/decision_tree.joblib)
.streamlit/config.toml       app theme (colours, fonts) and settings
static/fonts/                self-hosted IBM Plex fonts + licence
requirements.txt             pinned dependencies (research pipeline + app)
sample_data/sample_flows.csv 1,000 test-split flows for trying the app
tests/test_app.py            tests for the app (validation, predictions, UI)
notebooks/                   Google Colab notebook that runs the whole pipeline
docs/                        final project report and IEEE-format research paper (PDF and Word)
data/README.md               dataset source, licence, download steps, cleaning results
src/data.py                  load, clean, split; also clean.parquet with source file + row
src/make_sample_data.py      builds sample_data/sample_flows.csv from the test split
src/metrics.py               shared metric helpers (precision, recall, F1, FPR)
src/train.py                 tuning on the validation set, saves pipelines to models/
src/evaluate.py              final test evaluation, tables and figures
src/experiments.py           seeds, feature ablations, leakage splits
src/leakage_checks.py        data-level leakage checks (no training)
src/error_analysis.py        false positive / false negative analysis
src/summarize_experiments.py mean ± std tables and experiment figures
src/predict.py               predictions for a new CSV
models/                      trained pipelines (.joblib) and model_info.json
reports/                     tuning results, metrics, per-attack results, figures/
reports/EXPERIMENTS.md       write-up of all Track A experiments
reports/experiments/         raw runs and summaries (seeds, ablation, leakage)
reports/error_analysis/      error tables and example flows
```

## References

1. I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward generating a new intrusion
   detection dataset and intrusion traffic characterization," in *Proc. 4th Int. Conf.
   Information Systems Security and Privacy (ICISSP)*, 2018, pp. 108-116,
   doi: 10.5220/0006639801080116.
2. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*,
   vol. 12, pp. 2825-2830, 2011.
3. G. Engelen, V. Rimmer, and W. Joosen, "Troubleshooting an intrusion detection dataset:
   The CICIDS2017 case study," in *Proc. IEEE Security and Privacy Workshops (SPW)*, 2021,
   pp. 7-12, doi: 10.1109/SPW53761.2021.00009.

## AI-use statement

The code in `src/`, the app, the notebook and the drafts of the report and paper were
produced with Claude (Anthropic); the Scopus AI Deep Research report supplied by the
instructor was used to find related work. Full statement: section 10.2 of the report.
[Team to add: what you reviewed, changed or wrote yourselves.]
