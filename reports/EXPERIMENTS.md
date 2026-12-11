# Track A experiments: seeds, ablation, leakage and error analysis

This file explains the four experiments added after the first training run, and what each
one shows. Every number below comes from the CSV files in `reports/experiments/` and
`reports/error_analysis/`; the scripts that produce them are listed at the end.

## Rules followed in every experiment

- Same dataset (CICIDS2017 MachineLearningCVE, 2,522,362 flows after cleaning) and the same
  binary target (0 = BENIGN, 1 = any attack).
- Hyperparameters are the ones selected on the **seed-42 validation set** and saved in
  `models/model_info.json`. Nothing was re-tuned, and no decision used test results.
  - Logistic Regression: C = 10, no class weights, median imputer + StandardScaler
  - Decision Tree: max_depth = 20, no class weights, median imputer
  - Random Forest: 100 trees, max_depth = 20, class_weight = balanced_subsample, median imputer
- Inside one run, all models are trained on the same rows with the same features and
  evaluated on the same rows.
- Preprocessing (imputer, scaler) is fitted on the training rows of that run only.
- Standard deviation is the sample standard deviation (ddof = 1) over three seeds, so
  it is a rough estimate.

## 1. Repeated seeds (42, 123, 2026)

**Design.** The stratified 70/15/15 split was repeated with three seeds. The seed sets
both the split and the model's `random_state`. Logistic Regression (lbfgs solver) has no
randomness of its own, so its spread comes only from the split. Seed 42 reuses the saved
models; they reproduce the earlier test confusion matrices exactly.

**Test set, mean ± standard deviation over 3 seeds** (`seeds_summary.csv`)

| Model | Accuracy | Precision | Recall | F1 | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy (always BENIGN) | 0.8312 ± 0.0000 | 0 | 0 | 0 | 0% |
| Logistic Regression | 0.9569 ± 0.0006 | 0.8817 ± 0.0013 | 0.8601 ± 0.0025 | 0.8708 ± 0.0019 | 2.344 ± 0.023% |
| Decision Tree | 0.9989 ± 0.0001 | 0.9958 ± 0.0004 | 0.9980 ± 0.0002 | **0.9969 ± 0.0003** | **0.086 ± 0.008%** |
| Random Forest | 0.9989 ± 0.0001 | 0.9948 ± 0.0005 | **0.9985 ± 0.0002** | 0.9966 ± 0.0002 | 0.106 ± 0.010% |

Validation results are almost identical (Decision Tree F1 0.9970 ± 0.0001, Random Forest
0.9966 ± 0.0001; `seeds_summary.csv`).

**Per seed, test F1 / FPR** (`seeds_per_run.csv`)

| Seed | Decision Tree | Random Forest |
| --- | --- | --- |
| 42 | 0.9967 / 0.092% | 0.9966 / 0.111% |
| 123 | 0.9972 / 0.077% | 0.9968 / 0.094% |
| 2026 | 0.9967 / 0.088% | 0.9964 / 0.114% |

**What it shows.**
- The Decision Tree has the higher F1 and the lower false-positive rate in all three
  seeds. Random Forest has the higher recall in all three seeds.
- The F1 gap between them (0.0003) is about the size of one standard deviation, so the
  two tree models are practically tied on F1. The FPR gap (0.086% vs 0.106%, about 60
  fewer false alarms per 315,000 benign flows) is consistent across seeds.
- **The hypothesis (Random Forest has higher F1 and lower FPR) is not supported.**
- Logistic Regression is clearly worse: F1 0.87 and 27 times the Decision Tree's
  false-positive rate. Every model beats the dummy baseline, whose 83% accuracy comes with
  zero detections.
- Results barely move between seeds (largest F1 std 0.0019), so the single-split result
  reported earlier was not a lucky split.

## 2. Feature ablation

**Design.** Each model was retrained without one group of features, on the same three
splits and with the same hyperparameters. The change is measured per seed (ablated minus
full model) and then averaged, so split-to-split variation cancels out.

| Group removed | Features | Why this group |
| --- | --- | --- |
| Packet-length statistics | 16: Fwd/Bwd Packet Length Max, Min, Mean, Std; Min/Max Packet Length; Packet Length Mean, Std, Variance; Average Packet Size; Avg Fwd/Bwd Segment Size | The family the trees rely on most: 58.3% of Random Forest and 65.7% of Decision Tree impurity importance (computed on training data) |
| Destination Port | 1 | A port identifies a service, not behaviour. Error analysis showed Random Forest flags benign port-8080 traffic because Bot traffic in this dataset uses port 8080 |

**Change on the test set, mean ± std of the per-seed difference** (`ablation_summary.csv`)

| Model | Without packet-length group: F1 | Recall | FPR | Without Destination Port: F1 | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | -0.0322 ± 0.0040 | -0.0426 | +0.343 pp | +0.0075 ± 0.0010 | +0.0184 | +0.137 pp |
| Decision Tree | -0.0003 ± 0.0001 | -0.0009 | -0.006 pp | -0.0004 ± 0.0002 | -0.0004 | +0.010 pp |
| Random Forest | +0.0001 ± 0.0001 | +0.0001 | -0.001 pp | -0.0010 ± 0.0002 | -0.0017 | +0.005 pp |

(pp = percentage points of false-positive rate.)

**What it shows.**
- Removing the packet-length group barely affects the trees, even though it holds about
  60% of their importance. The remaining features (packet counts, total bytes, header
  lengths, window sizes) carry the same information, and the trees rebuild their splits
  from them. High importance here means "used first", not "needed".
- Logistic Regression does need this group: F1 falls by 0.032 and the false-positive rate
  rises by a third of a percentage point.
- Removing Destination Port costs Random Forest 0.0017 recall, about 110 more missed
  attacks per test set, which confirms that it uses the port as a shortcut. Its
  false-positive rate does not drop in exchange. For Logistic Regression the port is
  harmful as a linear feature (a port number is a label, not a quantity), so removing it
  raises recall.
- None of the ablations changes the ranking: Decision Tree ≈ Random Forest >> Logistic
  Regression.

## 3. Leakage from shared capture sessions

With a random split, flows from the same capture session, and often from the same attack
burst, land in both training and test. Three checks test whether this inflates the scores.

### 3a. Data-level checks (no training; `leakage_checks.py`)

- **Rows are in capture order.** Within each file, attack labels appear in the order of
  CIC's published attack schedule (for example Wednesday: slowloris, Slowhttptest, Hulk,
  GoldenEye; Thursday morning: Brute Force, XSS, SQL Injection;
  `row_order_check.csv`). Row position is used as an approximate time order below.
- **Identical flows with different labels.** 1,446 flows (0.06%) share all 78 feature
  values with a flow of the opposite label. In the seed-42 test set, 161 flows have an
  exact copy with the opposite label in training. No model using these features can get
  both copies right.
- **Near-copies across splits.** 64.6% of test flows have a training flow with identical
  non-timing features (everything except durations, inter-arrival times, rates and
  active/idle times) and the same label. For repetitive attacks the share is close to
  100% (DDoS 99.9%, PortScan 99.7%, slowloris 99.1%; `leakage_twins_by_label.csv`).
- Flows with a near-copy are not easier for the models: the Decision Tree's error rate is
  0.080% on them and 0.044% on flows without one (`leakage_error_by_twin.csv`). The
  copies alone do not explain the high scores, so the split-based tests below are needed.

### 3b. Time-block split (`leakage_time_block`)

**Design.** Inside every capture file and every label, flows are kept in capture order:
the first 70% go to training, the next 15% to validation and the last 15% to test. Class
proportions and attack types match the random split, but every test flow comes later in
time than all training flows of the same attack run. One run (seed 42 for the models).

| Model | Split | Precision | Recall | F1 | FPR |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic Regression | Random (3-seed mean) | 0.8817 | 0.8601 | 0.8708 | 2.344% |
| Logistic Regression | Time-block | 0.9411 | 0.6821 | 0.7909 | 0.867% |
| Decision Tree | Random (3-seed mean) | 0.9958 | 0.9980 | 0.9969 | 0.086% |
| Decision Tree | Time-block | 0.9979 | 0.9780 | 0.9878 | 0.042% |
| Random Forest | Random (3-seed mean) | 0.9948 | 0.9985 | 0.9966 | 0.106% |
| Random Forest | Time-block | 0.9987 | 0.9748 | 0.9866 | 0.026% |

**Detection rate per attack type, random split (seed 42) vs time-block**
(`leakage_per_attack.csv`; types whose rate changed by more than 2 points)

| Attack | Test flows | Decision Tree | Random Forest |
| --- | ---: | --- | --- |
| Bot | 292 | 74.7% → **0.0%** | 87.7% → **0.0%** |
| DoS slowloris | 807 | 99.8% → 88.2% | 99.9% → 89.8% |
| DoS Hulk | 25,927 | 99.9% → 96.7% | 99.9% → 96.0% |
| DoS Slowhttptest | 784 | 99.5% → 96.3% | 99.6% → 97.7% |
| Web Attack - XSS | 97 | 100.0% → 92.8% | 98.0% → 89.7% |
| SSH-Patator | 482 | 99.8% → 99.2% | 99.4% → 94.2% |
| Infiltration | 5 | 60% → 0% | 100% → 60% |

**What it shows.**
- **The random split overstates recall.** When test traffic comes later than the training
  traffic of the same attack, recall drops by 2 points for both trees and by 18 points
  for Logistic Regression.
- **Bot is the clearest case of leakage.** Both trees detect 75–88% of Bot flows when
  test flows are mixed in time with training flows, and none of the last 15% of the Bot
  session. With a random split the models recognise neighbours of flows they were
  trained on, not Bot behaviour in general.
- The false-positive rate does not get worse; it falls. Most of the drop comes from the
  Thursday infiltration file (Decision Tree: 182 false alarms there under the random
  split, 43 under the time-block split), where the benign-labelled scan flows described
  in section 4 are concentrated in one part of the session.
- The ranking does not change much: Decision Tree and Random Forest stay close (F1 0.9878
  vs 0.9866) and far ahead of Logistic Regression.
- Limitation: one run, so no spread; row order is an approximation of time.

### 3c. Train Monday–Thursday, test Friday (`leakage_day_holdout`)

**Design.** The models are trained on all Monday–Thursday flows (5 files, 1,926,056
flows) and tested on all three Friday files (596,306 flows). No capture session is shared
between training and test. Friday contains Bot and PortScan, which never occur on
Monday–Thursday, and DDoS, which is related to Wednesday's DoS attacks. This test
therefore mixes two questions: leakage, and detection of attack types never seen in
training. One run (seed 42 for the models).

| Model | Split | Precision | Recall | F1 | FPR |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic Regression | Random split, Friday test flows (3 seeds) | 0.9814 | 0.8619 | 0.9178 | 0.961% |
| Logistic Regression | Train Mon–Thu, test Friday | 0.9955 | 0.3814 | 0.5515 | 0.100% |
| Decision Tree | Random split, Friday test flows (3 seeds) | 0.9986 | 0.9974 | 0.9980 | 0.085% |
| Decision Tree | Train Mon–Thu, test Friday | 0.9990 | 0.3673 | 0.5371 | 0.021% |
| Random Forest | Random split, Friday test flows (3 seeds) | 0.9970 | 0.9985 | 0.9977 | 0.179% |
| Random Forest | Train Mon–Thu, test Friday | 0.9923 | 0.0963 | 0.1756 | 0.044% |

The "random split, Friday test flows" rows are the random-split test flows that come from
the Friday files, so both rows of each model are measured on the same kind of traffic.

**Detection rate on Friday when trained on Monday–Thursday**

| Label | Friday flows | Logistic Regression | Decision Tree | Random Forest |
| --- | ---: | ---: | ---: | ---: |
| BENIGN (flagged as attack) | 375,518 | 0.10% | 0.02% | 0.04% |
| DDoS | 128,016 | 65.7% | 63.0% | 16.5% |
| PortScan | 90,819 | 0.2% | 0.4% | 0.1% |
| Bot | 1,953 | 0.0% | 0.0% | 0.0% |

**What it shows.**
- **Benign traffic generalises; attacks do not.** Benign flows from a day the models never
  saw are still classified almost perfectly (0.02–0.10% false alarms).
- **Unseen attack types are missed.** PortScan and Bot traffic, which never appear in
  training, are missed almost completely. F1 falls from 0.998 to 0.54 (Decision Tree) and
  to 0.18 (Random Forest).
- **Only related attacks transfer.** DDoS is partly detected (63–66%) by the Decision Tree
  and Logistic Regression, because it resembles the Wednesday DoS attacks. Random Forest
  transfers worst (16.5%).
- **The high scores depend on having trained on the same attack type,** usually from the
  same capture session. They should not be read as the ability to detect new attacks.

## 4. Error analysis (seed-42 Decision Tree and Random Forest, test set)

**Counts** (`error_analysis/errors_summary.csv`)

| Model | False positives | False negatives | Errors | Errors with an identical opposite-label flow in training |
| --- | ---: | ---: | ---: | ---: |
| Decision Tree (selected) | 288 | 133 | 421 | 88 |
| Random Forest | 350 | 82 | 432 | 87 |
| Both wrong on the same flow | 229 | 38 | 267 | |

**Causes of the Decision Tree's errors.** For every wrong test flow, the training flows that
fall in the same tree leaf show what the flow "looked like" to the model
(`error_analysis/error_causes_decision_tree.csv`,
`figures/error_causes_decision_tree.png`).

| Cause | Errors | Share | Identical opposite-label flow in training | Looked like |
| --- | ---: | ---: | ---: | --- |
| FP: benign-labelled scan flows in the Thursday infiltration session | 170 | 40.4% | 65 | PortScan |
| FN: Bot flows that look like benign traffic | 74 | 17.6% | 0 | BENIGN |
| FP: benign web traffic (80/443) that looks like DoS or web attacks | 60 | 14.3% | 17 | DoS Hulk |
| FN: DoS/DDoS flows that look like benign web requests | 40 | 9.5% | 4 | BENIGN |
| FP: benign port-8080 traffic that looks like Bot | 34 | 8.1% | 0 | Bot |
| FP: other benign flows (various ports, incl. FTP 21 and SMB 445) | 24 | 5.7% | 0 | Bot |
| FN: other attacks (PortScan, web, brute force, infiltration) | 19 | 4.5% | 2 | BENIGN |

**Findings.**
1. **The largest group of false positives is probably a labelling problem, not a model
   problem.** 170 false alarms are BENIGN-labelled flows from the Thursday-afternoon
   infiltration file. Each goes to a different destination port, and the tree puts
   them in leaves filled with PortScan training flows; 65 have exactly the same features
   as PortScan-labelled flows. The CIC dataset page lists a second step of that attack,
   "Portscan + Nmap" from the infected Vista machine (192.168.10.8) to all other clients,
   yet only 36 flows in the file are labelled Infiltration. Engelen et al. (2021) note that
   CICIDS2017 labels were assigned from source/destination IP and a time window only.
   These flows are most likely scan traffic labelled BENIGN. The CSV files have no IP
   addresses, so this cannot be confirmed flow by flow.
2. **88 of the 421 errors are impossible to avoid with these features:** an identical flow
   with the opposite label is in the training set.
3. **Bot is the hardest attack and the main difference between the two trees.** 198 of the
   293 Bot test flows use port 8080. The Decision Tree detects 66.7% of them, Random Forest
   91.4% (`bot_detection_by_port.csv`). Random Forest pays for this with false alarms on
   benign port-8080 traffic: 97 of the 201 benign 8080 flows in the test set (48%), against
   35 (17%) for the Decision Tree (`fp_by_port.csv`).
4. **Missed DoS/DDoS flows look like normal web requests.** Their leaves are mostly benign
   (median predicted probability of attack 0.00), so they are confident misses.
5. **The two models fail differently.** 247 of the Decision Tree's 421 errors have a
   predicted attack probability above 0.9 (confident mistakes; leaves are nearly pure),
   while 226 of Random Forest's 432 errors lie between 0.4 and 0.9
   (`error_confidence.csv`). Moving the decision threshold could trade false positives
   for false negatives in Random Forest, but would change little for the Decision Tree.
   (Any threshold must be chosen on the validation set, not the test set.)

**Examples.** `error_analysis/error_examples_decision_tree.csv` lists 21 wrong flows, 3 per
cause, with their label, source file, row, predicted probabilities, what they looked like,
and key features. `all_errors_decision_tree.csv` has all 421.

## 5. Answer to the research question

On CICIDS2017 with this setup, the **Decision Tree gives the best balance** between detecting
attacks and avoiding false alarms: the highest F1 in all three seeds (0.9969 ± 0.0003) and
the lowest false-positive rate (0.086 ± 0.008%). Random Forest detects slightly more
attacks (recall 0.9985 vs 0.9980) at a higher false-alarm rate, much of it from relying
on port 8080. The hypothesis that Random Forest would win on both F1 and false-positive
rate is not supported. Logistic Regression is far behind both trees.

All of these scores are optimistic. When the test traffic comes later in time than the
training traffic, recall falls by about 2 points and Bot traffic is no longer detected at
all. When whole days are held out, attack types not seen in training (PortScan, Bot) are
missed almost completely, while benign traffic is still recognised. A large share of the
remaining false positives are probably mislabelled scan flows.

## Reproducing

```bash
python src/data.py                       # also writes data/processed/clean.parquet (source file + row)
python src/experiments.py                # seeds, ablations, leakage splits (~75 min on 2 CPUs)
python src/leakage_checks.py             # data-level leakage checks (~2 min)
python src/error_analysis.py             # error analysis of the saved seed-42 models (~2 min)
python src/summarize_experiments.py      # tables and figures
```

## References

1. I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward generating a new intrusion
   detection dataset and intrusion traffic characterization," in *Proc. ICISSP*, 2018,
   pp. 108-116, doi: 10.5220/0006639801080116.
2. G. Engelen, V. Rimmer, and W. Joosen, "Troubleshooting an intrusion detection dataset:
   The CICIDS2017 case study," in *Proc. IEEE Security and Privacy Workshops (SPW)*, 2021,
   pp. 7-12, doi: 10.1109/SPW53761.2021.00009.
3. Canadian Institute for Cybersecurity, "Intrusion detection evaluation dataset
   (CIC-IDS2017)," https://www.unb.ca/cic/datasets/ids-2017.html
