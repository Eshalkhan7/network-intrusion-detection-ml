# Data

## Source

CICIDS2017 (Intrusion Detection Evaluation Dataset), Canadian Institute for Cybersecurity,
University of New Brunswick: https://www.unb.ca/cic/datasets/ids-2017.html

We use the `MachineLearningCVE` / `MachineLearningCSV` release: eight CSV files, one per
capture session, with 78 flow features and one `Label` column.

## Licence and attribution

The dataset is published by CIC for research use. The dataset page asks users to cite:

I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward generating a new intrusion
detection dataset and intrusion traffic characterization," in *Proc. 4th Int. Conf.
Information Systems Security and Privacy (ICISSP)*, 2018, pp. 108-116,
doi: 10.5220/0006639801080116.

The raw files are not committed to this repository (about 840 MB).

## Download steps

1. Download `MachineLearningCSV.zip` from the dataset page above.
2. Extract the eight CSV files into `data/raw/` (flat, no sub-folders):

| File | Rows |
| --- | ---: |
| Monday-WorkingHours.pcap_ISCX.csv | 529,918 |
| Tuesday-WorkingHours.pcap_ISCX.csv | 445,909 |
| Wednesday-workingHours.pcap_ISCX.csv | 692,703 |
| Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 170,366 |
| Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 288,602 |
| Friday-WorkingHours-Morning.pcap_ISCX.csv | 191,033 |
| Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 286,467 |
| Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 225,745 |
| **Total** | **2,830,743** |

3. Run `python src/data.py`. It writes `data/processed/{train,val,test}.parquet` and
   `data/processed/data_summary.json`.

## What cleaning produces

| Step | Result |
| --- | --- |
| Combined rows | 2,830,743 rows x 79 columns |
| +/-inf replaced with NaN | 4,376 infinite values |
| Exact duplicates removed | 308,381 |
| Rows after cleaning | 2,522,362 |
| Class balance | 83.12% BENIGN, 16.88% MALICIOUS |
| Train / validation / test | 1,765,653 / 378,354 / 378,355 (stratified by attack label, seed 42) |

After de-duplication, 1,564 rows have missing values, all in `Flow Bytes/s` and
`Flow Packets/s` (1,093 train, 246 validation, 225 test). They are filled with the
training-set median inside each model pipeline, so nothing is learned from validation or
test data.

## Privacy

The MachineLearningCVE files contain flow statistics only: no IP addresses, payloads or
timestamps. The traffic was generated in CIC's test bed, not collected from real users.
