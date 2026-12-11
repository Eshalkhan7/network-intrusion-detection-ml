"""Create sample_data/sample_flows.csv for trying the web app.

Takes 1,000 flows from the seed-42 TEST split (flows the saved models never trained on):
700 benign flows and 300 attack flows spread over the attack types (rare types are kept
in full up to their available count). Columns: the 78 model features in model order,
followed by the original Label column, which the app ignores for prediction.

Usage:
    python src/make_sample_data.py
"""

import argparse
import json
from pathlib import Path

import pandas as pd

LABEL_COL = "Label"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("--info", type=Path, default=Path("models/model_info.json"))
    parser.add_argument("--out", type=Path, default=Path("sample_data/sample_flows.csv"))
    parser.add_argument("--benign", type=int, default=700)
    parser.add_argument("--attacks", type=int, default=300)
    args = parser.parse_args()

    features = json.loads(args.info.read_text())["feature_names"]
    test = pd.read_parquet(args.test, columns=features + [LABEL_COL])

    benign = test[test[LABEL_COL] == "BENIGN"].sample(args.benign, random_state=42)
    attacks = test[test[LABEL_COL] != "BENIGN"]
    types = attacks[LABEL_COL].value_counts().sort_values()
    per_type, remaining, picked = {}, args.attacks, []
    for i, (label, count) in enumerate(types.items()):      # smallest types first
        share = remaining // (len(types) - i)
        n = min(count, share)
        per_type[label] = n
        remaining -= n
    for label, n in per_type.items():
        picked.append(attacks[attacks[LABEL_COL] == label].sample(n, random_state=42))

    sample = pd.concat([benign] + picked).sample(frac=1, random_state=42)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.out, index=False)
    print(f"Wrote {len(sample)} rows to {args.out}")
    print(sample[LABEL_COL].value_counts().to_string())


if __name__ == "__main__":
    main()
