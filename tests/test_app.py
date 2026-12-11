"""Tests for app.py (run from the project root):  python -m pytest -q tests/

The app's predictions are compared with predictions made directly by the saved Decision
Tree pipeline. One test also runs the whole seed-42 test split (378,355 flows) through the
app's CSV path; it is skipped when data/processed/test.parquet is not available.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app  # noqa: E402  (app.py in the project root)

FEATURES = json.loads((ROOT / "models" / "model_info.json").read_text())["feature_names"]
SAMPLE = ROOT / "sample_data" / "sample_flows.csv"
TEST_PARQUET = ROOT / "data" / "processed" / "test.parquet"


@pytest.fixture(scope="module")
def model():
    pipe, features = app.load_model()
    return pipe


@pytest.fixture(scope="module")
def direct_model():
    """The saved pipeline loaded independently of the app."""
    return joblib.load(ROOT / "models" / "decision_tree.joblib")


@pytest.fixture(scope="module")
def sample_df():
    return pd.read_csv(SAMPLE)


def to_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def run(raw: bytes, model):
    return app.run_pipeline(raw, model, FEATURES)


def direct_predictions(df: pd.DataFrame, pipe) -> tuple[np.ndarray, np.ndarray]:
    X = df[FEATURES].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return pipe.predict(X), pipe.predict_proba(X)[:, 1]


# ----------------------------------------------------------------------------- schema
def test_model_schema_is_78_features_in_saved_order(model):
    assert len(FEATURES) == 78 and len(set(FEATURES)) == 78
    assert list(model.feature_names_in_) == FEATURES
    assert list(model.classes_) == [0, 1]


# ----------------------------------------------------------------------------- valid input
def test_sample_matches_direct_model(model, direct_model, sample_df):
    results, prepared = run(SAMPLE.read_bytes(), model)
    pred, proba = direct_predictions(sample_df, direct_model)
    assert len(results) == len(sample_df) == 1000
    assert (results["Prediction"] == np.where(pred == 1, "MALICIOUS", "BENIGN")).all()
    assert np.allclose(results["P(malicious)"], proba.round(4))
    assert results["Row"].tolist() == list(range(1, 1001))
    assert prepared.extra_columns == ["Label"] and not prepared.reordered


def test_original_cicids_headers_with_spaces(model, direct_model, sample_df):
    # Original CICIDS2017 files use leading spaces and repeat 'Fwd Header Length'.
    raw = sample_df.copy()
    header = [(" " + c if i % 2 else c) for i, c in enumerate(raw.columns)]
    header = ["Fwd Header Length" if c.strip() == "Fwd Header Length.1" else c for c in header]
    text = ",".join(header) + "\n" + raw.to_csv(index=False, header=False)
    results, _ = run(text.encode(), model)
    pred, _ = direct_predictions(sample_df, direct_model)
    assert (results["Prediction"] == np.where(pred == 1, "MALICIOUS", "BENIGN")).all()


def test_shuffled_order_and_extra_columns(model, direct_model, sample_df):
    df = sample_df.copy()
    df["Flow ID"] = "f" + df.index.astype(str)
    df["Comment"] = "x"
    df = df[list(np.random.default_rng(0).permutation(df.columns))]
    results, prepared = run(to_bytes(df), model)
    pred, _ = direct_predictions(sample_df, direct_model)
    assert prepared.reordered
    assert set(prepared.extra_columns) == {"Label", "Flow ID", "Comment"}
    assert (results["Prediction"] == np.where(pred == 1, "MALICIOUS", "BENIGN")).all()
    assert "Flow ID" in results.columns and "Comment" not in results.columns


def test_missing_and_infinite_values_are_filled_like_training(model, direct_model, sample_df):
    df = sample_df.copy()
    df.loc[0, "Flow Bytes/s"] = np.inf
    df.loc[1, "Flow Packets/s"] = -np.inf
    df.loc[2, "Flow Duration"] = np.nan
    text = to_bytes(df).decode().replace("inf,", "Infinity,", 1)
    results, prepared = run(text.encode(), model)
    pred, proba = direct_predictions(df, direct_model)   # imputer inside the pipeline fills NaN
    assert prepared.filled_values == 3 and prepared.rows_with_filled_values == 3
    assert (results["Prediction"] == np.where(pred == 1, "MALICIOUS", "BENIGN")).all()
    assert np.allclose(results["P(malicious)"], proba.round(4))


def test_label_agreement_on_sample(model, sample_df):
    results, _ = run(SAMPLE.read_bytes(), model)
    truth = np.where(sample_df["Label"] == "BENIGN", "BENIGN", "MALICIOUS")
    assert app.label_agreement(results) == pytest.approx((results["Prediction"] == truth).mean())


# ----------------------------------------------------------------------------- invalid input
@pytest.mark.parametrize("raw, message", [
    (b"", "empty"),
    (b"\x89PNG\r\n\x1a\n\x00\x00\x00binary", "does not look like a CSV"),
    (b"a,b\n1,2,3,4\n5,6,7,8,9\n", "could not be read as CSV"),
])
def test_unreadable_files(model, raw, message):
    with pytest.raises(app.InputError, match=message):
        run(raw, model)


def test_header_only(model):
    with pytest.raises(app.InputError, match="no data rows"):
        run((",".join(FEATURES) + "\n").encode(), model)


def test_missing_columns_are_listed(model, sample_df):
    df = sample_df.drop(columns=["Flow Duration", "Destination Port", "Idle Min"])
    with pytest.raises(app.InputError) as err:
        run(to_bytes(df), model)
    assert "3 of the 78 required feature columns are missing" in err.value.title
    assert {"'Flow Duration'", "'Destination Port'", "'Idle Min'"} <= set(err.value.details)


def test_misspelled_column_gets_suggestion(model, sample_df):
    df = sample_df.rename(columns={"Flow Duration": "flow duration"})
    with pytest.raises(app.InputError) as err:
        run(to_bytes(df), model)
    assert any("similar column: 'flow duration'" in d for d in err.value.details)


def test_file_without_header_row(model, sample_df):
    raw = sample_df[FEATURES].to_csv(index=False, header=False).encode()
    with pytest.raises(app.InputError, match="no header row"):
        run(raw, model)


def test_unrelated_csv(model):
    with pytest.raises(app.InputError, match="78 of the 78"):
        run(b"name,age\nalice,30\nbob,25\n", model)


def test_non_numeric_values_rejected(model, sample_df):
    df = sample_df.copy().astype({"Flow Duration": "object"})
    df.loc[5, "Flow Duration"] = "fast"
    with pytest.raises(app.InputError) as err:
        run(to_bytes(df), model)
    assert "not numbers" in err.value.title
    assert "line 7: 'fast'" in err.value.details[0]


def test_duplicate_columns_after_stripping(model, sample_df):
    df = sample_df.copy()
    text = to_bytes(df).decode().replace("Label", " Flow Duration", 1)
    with pytest.raises(app.InputError, match="more than once"):
        run(text.encode(), model)


# ----------------------------------------------------------------------------- full test split
@pytest.mark.skipif(not TEST_PARQUET.exists(), reason="data/processed/test.parquet not available")
def test_full_test_split_matches_direct_model(model, direct_model):
    test = pd.read_parquet(TEST_PARQUET)
    raw = test.to_csv(index=False).encode()           # through the app's CSV reader
    results, prepared = run(raw, model)
    X = test[FEATURES]                                 # float32, as stored after cleaning
    pred = direct_model.predict(X)
    proba = direct_model.predict_proba(X)[:, 1]
    assert len(results) == len(test) == 378_355
    assert (results["Prediction"].to_numpy() == np.where(pred == 1, "MALICIOUS", "BENIGN")).all()
    assert np.allclose(results["P(malicious)"], proba.round(4))
    assert ((proba > 0.5) == (pred == 1)).all()        # threshold described in the app
    saved = pd.read_csv(ROOT / "reports" / "test_metrics.csv").set_index("model").loc["decision_tree"]
    y = test["target"].to_numpy()
    assert int(((pred == 1) & (y == 0)).sum()) == saved["fp"]
    assert int(((pred == 0) & (y == 1)).sum()) == saved["fn"]


# ----------------------------------------------------------------------------- Streamlit UI
def test_streamlit_app_runs_with_sample():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Network Intrusion Detection System"
    at.button[0].click().run()                          # "Use the sample file"
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    sample = pd.read_csv(SAMPLE)
    pipe = joblib.load(ROOT / "models" / "decision_tree.joblib")
    n_mal = int(pipe.predict(sample[FEATURES].astype(np.float32)).sum())
    assert metrics == {"Total records": "1,000", "Benign records": f"{1000 - n_mal:,}",
                       "Malicious records": f"{n_mal:,}"}
    assert len(at.dataframe) >= 1
