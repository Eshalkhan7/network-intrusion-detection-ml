"""Network Intrusion Detection System: Streamlit web app.

Classifies network flow records (CICFlowMeter features, as in CICIDS2017) as BENIGN or
MALICIOUS with the saved Decision Tree pipeline (models/decision_tree.joblib).

Run locally:
    streamlit run app.py

The app needs only the files in models/ (and, optionally, sample_data/ and reports/).
It does not need the CICIDS2017 training data. The visual theme lives in
.streamlit/config.toml, with self-hosted IBM Plex fonts in static/fonts/.
"""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "decision_tree.joblib"
INFO_PATH = APP_DIR / "models" / "model_info.json"
SAMPLE_PATH = APP_DIR / "sample_data" / "sample_flows.csv"
SEEDS_SUMMARY_PATH = APP_DIR / "reports" / "experiments" / "seeds_summary.csv"

TRAINED_SKLEARN_VERSION = "1.9.1"   # the .joblib file must be loaded with this version
LABEL_COLUMN = "Label"
# Identifier columns copied into the results table when the upload contains them.
PASSTHROUGH_COLUMNS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp",
                       LABEL_COLUMN]
MISSING_TOKENS = {"", "nan", "na", "n/a", "null", "none"}


class InputError(Exception):
    """A problem with the uploaded file, explained in a message for the user."""

    def __init__(self, title: str, details: list[str] | None = None):
        super().__init__(title)
        self.title = title
        self.details = details or []


@dataclass
class PreparedInput:
    X: pd.DataFrame                       # 78 features, model order, float32
    passthrough: pd.DataFrame             # identifier / label columns kept for the output
    extra_columns: list[str] = field(default_factory=list)
    reordered: bool = False
    filled_values: int = 0                # missing or infinite values filled by the model
    rows_with_filled_values: int = 0


# --------------------------------------------------------------------------- model
def load_model(model_path: Path = MODEL_PATH, info_path: Path = INFO_PATH):
    """Load the Decision Tree pipeline and its 78 feature names; check they agree."""
    for path in (model_path, info_path):
        if not path.exists():
            raise FileNotFoundError(f"Required model file not found: {path.relative_to(APP_DIR)}")
    if sklearn.__version__ != TRAINED_SKLEARN_VERSION:
        raise RuntimeError(
            f"scikit-learn {sklearn.__version__} is installed, but the model was saved with "
            f"{TRAINED_SKLEARN_VERSION}. Install the versions in requirements.txt.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        pipe = joblib.load(model_path)
    features = json.loads(info_path.read_text())["feature_names"]
    if list(getattr(pipe, "feature_names_in_", [])) != features:
        raise RuntimeError("models/model_info.json does not match the features of the saved model.")
    return pipe, features


# --------------------------------------------------------------------------- input
def read_csv(source) -> pd.DataFrame:
    """Read a CSV from a path, bytes or file-like object, with clear errors."""
    data = source if isinstance(source, (str, Path)) else None
    raw = None
    if data is None:
        raw = source if isinstance(source, bytes) else source.getvalue()
        if len(raw) == 0:
            raise InputError("The file is empty.")
        if b"\x00" in raw[:4096]:
            raise InputError("This does not look like a CSV text file.",
                             ["It contains binary data. Export the data as CSV and try again."])
    for encoding in ("utf-8", "latin-1"):
        try:
            buf = data if data is not None else io.BytesIO(raw)
            return pd.read_csv(buf, low_memory=False, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            raise InputError("The file is empty or has no header row.")
        except pd.errors.ParserError as exc:
            raise InputError("The file could not be read as CSV.", [str(exc).strip()])
    raise InputError("The file could not be decoded as text (tried UTF-8 and Latin-1).")


def _suggest(name: str, candidates: list[str]) -> str:
    match = difflib.get_close_matches(name, candidates, n=1, cutoff=0.75)
    return f" (found similar column: '{match[0]}')" if match else ""


def prepare_features(df: pd.DataFrame, features: list[str]) -> PreparedInput:
    """Check the uploaded table against the model's features and return model-ready input.

    - Column names are compared after removing surrounding spaces, so original CICIDS2017
      headers such as ' Destination Port' are accepted. Names are case-sensitive.
    - All 78 features must be present; otherwise nothing is predicted.
    - Extra columns are ignored; columns are put into the model's order.
    - Text that is not a number is rejected. Empty cells, NaN and +/-Infinity are treated as
      missing and filled by the model's own imputer (training-set medians), as in training.
    """
    if df.shape[1] == 0:
        raise InputError("The file has no columns.")
    if len(df) == 0:
        raise InputError("The file has a header row but no data rows.")

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    dupes = sorted({c for c in df.columns if list(df.columns).count(c) > 1})
    if dupes:
        raise InputError("Some column names appear more than once.",
                         [f"Duplicate column: '{c}'" for c in dupes])

    missing = [f for f in features if f not in df.columns]
    if missing:
        present = [c for c in df.columns if c not in features]
        details = [f"'{m}'{_suggest(m, present)}" for m in missing[:15]]
        if len(missing) > 15:
            details.append(f"... and {len(missing) - 15} more")
        hint = ""
        if all(_looks_numeric(c) for c in df.columns[: min(5, len(df.columns))]):
            hint = " The first row looks like data, so the file may have no header row."
        raise InputError(
            f"{len(missing)} of the {len(features)} required feature columns are missing.{hint}",
            details)

    extra = [c for c in df.columns if c not in features]
    reordered = [c for c in df.columns if c in features] != features

    X = df[features]
    bad = []
    converted = {}
    for col in features:
        s = X[col]
        if pd.api.types.is_bool_dtype(s):
            bad.append(f"'{col}': contains true/false values")
            continue
        if pd.api.types.is_numeric_dtype(s):
            converted[col] = s.astype(np.float64)
            continue
        num = pd.to_numeric(s, errors="coerce")
        text = s.astype("string").str.strip().str.lower()
        invalid = num.isna() & s.notna() & ~text.isin(MISSING_TOKENS)
        if invalid.any():
            rows = invalid[invalid].index[:3]
            examples = ", ".join(f"line {i + 2}: '{s.loc[i]}'" for i in rows)
            bad.append(f"'{col}': {int(invalid.sum())} non-numeric value(s), e.g. {examples}")
        converted[col] = num.astype(np.float64)
    if bad:
        raise InputError("Some feature columns contain values that are not numbers.", bad[:15])

    values = pd.DataFrame(converted, index=df.index)[features].to_numpy(dtype=np.float64,
                                                                         copy=True)
    values[~np.isfinite(values)] = np.nan
    with np.errstate(over="ignore"):
        values32 = values.astype(np.float32)       # same dtype as the training data
    values32[~np.isfinite(values32)] = np.nan     # values beyond float32 range
    missing_mask = np.isnan(values32)
    X32 = pd.DataFrame(values32, columns=features, index=df.index)

    passthrough = df[[c for c in PASSTHROUGH_COLUMNS if c in df.columns]]
    return PreparedInput(X=X32, passthrough=passthrough, extra_columns=extra,
                         reordered=reordered, filled_values=int(missing_mask.sum()),
                         rows_with_filled_values=int(missing_mask.any(axis=1).sum()))


def _looks_numeric(name: str) -> bool:
    try:
        float(name)
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------- predict
def predict(pipe, prepared: PreparedInput) -> pd.DataFrame:
    """Predictions table: row number, identifier columns, prediction and probability."""
    pred = pipe.predict(prepared.X)
    proba = pipe.predict_proba(prepared.X)[:, list(pipe.classes_).index(1)]
    out = pd.DataFrame({"Row": np.arange(1, len(pred) + 1)}, index=prepared.X.index)
    for col in prepared.passthrough.columns:
        out[col] = prepared.passthrough[col]
    port = prepared.X["Destination Port"].to_numpy(dtype=np.float64)
    ok = np.isfinite(port) & (np.abs(port) < 2**31)
    out["Destination Port"] = pd.array(np.where(ok, np.round(port), 0).astype(np.int64),
                                       dtype="Int64")
    out.loc[~ok, "Destination Port"] = pd.NA
    out["Prediction"] = np.where(pred == 1, "MALICIOUS", "BENIGN")
    out["P(malicious)"] = proba.round(4)
    return out.reset_index(drop=True)


def label_agreement(results: pd.DataFrame) -> float | None:
    """Share of rows whose prediction matches the file's own Label column, if there is one."""
    if LABEL_COLUMN not in results.columns:
        return None
    labels = results[LABEL_COLUMN].astype("string").str.strip()
    known = labels.notna() & (labels != "")
    if not known.any():
        return None
    truth = np.where(labels[known].str.upper() == "BENIGN", "BENIGN", "MALICIOUS")
    return float((results.loc[known, "Prediction"].to_numpy() == truth).mean())


def run_pipeline(source, pipe, features) -> tuple[pd.DataFrame, PreparedInput]:
    prepared = prepare_features(read_csv(source), features)
    return predict(pipe, prepared), prepared


# --------------------------------------------------------------------------- UI helpers
INK, MUTED, LINE = "#13263D", "#5A6B80", "#D2DAE4"
AQUA = "#00808A"
BENIGN_TEXT, BENIGN_TINT, BENIGN_EDGE, BENIGN_FILL = "#1E6B4A", "#E4F1EA", "#2E8A60", "#BCD9C8"
MAL_TEXT, MAL_TINT, MAL_EDGE = "#A3261E", "#FBE7E5", "#C8382E"
STYLE_MAX_CELLS = 300_000          # larger tables are shown without cell colours (speed)

CSS = f"""
<style>
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; max-width: 1200px; }}

/* Title block */
.stApp h1 {{ font-size: 2.6rem; letter-spacing: -0.01em; line-height: 1.1; color: {INK}; }}
.nids-lede {{ color: {MUTED}; font-size: 1.05rem; line-height: 1.55; max-width: 68ch;
              margin: -0.4rem 0 1.4rem 0; }}
.stApp h3 {{ font-size: 1.35rem; color: {INK}; }}

/* Panels */
.st-key-upload_panel, .st-key-strip_panel, .st-key-table_panel {{
    background: #FFFFFF; border-radius: 0.6rem; }}
[data-testid="stFileUploaderDropzone"] {{
    background: #F6FAFB; border: 1.5px dashed #7FBFC4; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: {AQUA}; background: #EEF7F8; }}

/* Secondary actions: aqua outline */
.st-key-btn_sample button, .st-key-btn_template button {{
    background: #FFFFFF; color: {AQUA}; border: 1.5px solid {AQUA}; font-weight: 600; }}
.st-key-btn_sample button:hover, .st-key-btn_template button:hover {{
    background: #E0F2F3; color: #006B74; border-color: #006B74; }}
.st-key-btn_download button {{ font-weight: 600; padding: 0.55rem 1.2rem; }}

/* Verdict cards: colour lives on the edge and the share line, text stays ink */
.st-key-kpi_total, .st-key-kpi_benign, .st-key-kpi_malicious {{
    background: #FFFFFF; border-radius: 0.6rem; border-left-width: 5px !important; }}
.st-key-kpi_total {{ border-left-color: {INK} !important; }}
.st-key-kpi_benign {{ border-left-color: {BENIGN_EDGE} !important; }}
.st-key-kpi_malicious {{ border-left-color: {MAL_EDGE} !important; }}
[data-testid="stMetricValue"] {{ font-family: "IBM Plex Sans Condensed", sans-serif;
    font-weight: 700; font-size: 2.4rem; color: {INK}; }}
[data-testid="stMetricLabel"] p {{ font-weight: 600; font-size: 0.95rem; color: {MUTED}; }}
.nids-share {{ font-size: 0.9rem; margin: -1rem 0 0 0; }}
.nids-share.benign {{ color: {BENIGN_TEXT}; }}
.nids-share.malicious {{ color: {MAL_TEXT}; }}
.nids-share.total {{ color: {MUTED}; }}

/* Traffic strip */
.nids-strip-head {{ display: flex; justify-content: space-between; align-items: baseline;
                    flex-wrap: wrap; gap: 0.5rem; }}
.nids-strip-head strong {{ font-family: "IBM Plex Sans Condensed", sans-serif;
                           font-size: 1.15rem; color: {INK}; }}
.nids-strip-head span {{ color: {MUTED}; font-size: 0.9rem; }}
.nids-strip svg {{ width: 100%; height: 46px; display: block; margin: 0.5rem 0 0.25rem 0; }}
.nids-strip-axis {{ display: flex; justify-content: space-between; color: {MUTED};
                    font-size: 0.8rem; }}
.nids-legend {{ display: flex; gap: 1.2rem; flex-wrap: wrap; margin-top: 0.5rem;
                font-size: 0.88rem; color: {INK}; }}
.nids-legend i {{ display: inline-block; width: 0.85rem; height: 0.85rem; border-radius: 2px;
                  margin-right: 0.35rem; vertical-align: -0.1rem; }}

/* Sidebar: instrument panel */
[data-testid="stSidebar"] h2 {{ font-size: 1.25rem; color: #FFFFFF; }}
.nids-spec {{ margin: 0.3rem 0 1.1rem 0; }}
.nids-spec div {{ display: flex; justify-content: space-between; gap: 0.8rem;
                  padding: 0.38rem 0; border-bottom: 1px solid #2A4466; font-size: 0.92rem; }}
.nids-spec div span:first-child {{ color: #9FB0C4; }}
.nids-spec div span:last-child {{ color: #FFFFFF; font-weight: 500; text-align: right; }}
.nids-side-title {{ color: #FFFFFF; font-weight: 600; margin: 0.6rem 0 0.2rem 0; }}
.nids-side-note {{ color: #B7C4D4; font-size: 0.88rem; line-height: 1.5; }}
.nids-side-note li {{ margin-bottom: 0.35rem; }}

.nids-footer {{ color: {MUTED}; font-size: 0.82rem; margin-top: 2rem;
                border-top: 1px solid {LINE}; padding-top: 0.8rem; }}
</style>
"""


def _mix(c1: str, c2: str, t: float) -> str:
    """Blend two hex colours; t = 0 gives c1, t = 1 gives c2."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def traffic_strip_html(is_malicious: np.ndarray, max_bars: int = 1000) -> str:
    """One bar per record in file order (or per block of records for large files)."""
    n = len(is_malicious)
    blocks = np.array_split(np.arange(n), min(n, max_bars))
    per_block = blocks[0].size if n > max_bars else 1
    width = 1000 / len(blocks)
    gap = min(1.0, width * 0.25) if len(blocks) <= 300 else 0.0
    rects = []
    for i, idx in enumerate(blocks):
        k = int(is_malicious[idx].sum())
        share = k / idx.size
        color = BENIGN_FILL if k == 0 else _mix("#E79A92", "#9E2219", share)
        rows = f"Row {idx[0] + 1}" if idx.size == 1 else f"Rows {idx[0] + 1}-{idx[-1] + 1}"
        verdict = ("malicious" if k else "benign") if idx.size == 1 else f"{k} of {idx.size} malicious"
        rects.append(f'<rect x="{i * width:.3f}" y="0" width="{max(width - gap, 0.6):.3f}" '
                     f'height="40" fill="{color}"><title>{rows}: {verdict}</title></rect>')
    if per_block == 1:
        explain = "Each bar is one record, in file order."
        legend = (f'<span><i style="background:{BENIGN_FILL}"></i>Benign</span>'
                  f'<span><i style="background:{MAL_EDGE}"></i>Malicious</span>')
    else:
        explain = (f"Each bar is a block of about {per_block:,} records, in file order; "
                   "darker red means more malicious records in the block.")
        legend = (f'<span><i style="background:{BENIGN_FILL}"></i>No malicious records</span>'
                  f'<span><i style="background:linear-gradient(90deg,#E79A92,#9E2219)"></i>'
                  f'Some to all records malicious</span>')
    n_mal = int(is_malicious.sum())
    aria = f"Traffic strip of {n:,} records, {n_mal:,} predicted malicious"
    return (
        '<div class="nids-strip">'
        f'<div class="nids-strip-head"><strong>Where the attacks are</strong>'
        f'<span>{explain}</span></div>'
        f'<svg viewBox="0 0 1000 40" preserveAspectRatio="none" role="img" '
        f'aria-label="{aria}">{"".join(rects)}</svg>'
        f'<div class="nids-strip-axis"><span>Row 1</span><span>Row {n:,}</span></div>'
        f'<div class="nids-legend">{legend}</div></div>')


def styled_table(table: pd.DataFrame):
    """Colour the Prediction cells; plain table for very large results."""
    if table.size > STYLE_MAX_CELLS or table.empty:
        return table

    def verdict_style(v):
        if v == "MALICIOUS":
            return f"color:{MAL_TEXT};background-color:{MAL_TINT};font-weight:600"
        return f"color:{BENIGN_TEXT};background-color:{BENIGN_TINT};font-weight:600"

    return table.style.map(verdict_style, subset=["Prediction"]).format(
        {"P(malicious)": "{:.4f}"})


# --------------------------------------------------------------------------- UI
def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Network Intrusion Detection System", page_icon="🛡️",
                       layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    @st.cache_resource
    def cached_model():
        return load_model()

    @st.cache_data(max_entries=3, show_spinner=False)
    def cached_run(file_bytes: bytes):
        pipe, features = cached_model()
        return run_pipeline(file_bytes, pipe, features)

    st.title("Network Intrusion Detection System")
    st.markdown(
        '<p class="nids-lede">Upload network flow records and each one is labelled '
        "<b>BENIGN</b> or <b>MALICIOUS</b> by a Decision Tree trained on CICIDS2017, the "
        "Canadian Institute for Cybersecurity's intrusion dataset. Each record is one flow "
        "described by 78 CICFlowMeter features.</p>", unsafe_allow_html=True)

    try:
        pipe, features = cached_model()
    except Exception as exc:  # shown to the user instead of a stack trace
        st.error(f"The model could not be loaded: {exc}")
        st.stop()

    with st.sidebar:
        st.header("About the model")
        spec = [("Model", "Decision Tree, depth 20"), ("Trained on", "1,765,653 flows"),
                ("Dataset", "CICIDS2017"), ("Input", f"{len(features)} flow features"),
                ("Chosen by", "Validation F1")]
        rows = "".join(f"<div><span>{k}</span><span>{v}</span></div>" for k, v in spec)
        st.markdown(f'<div class="nids-spec">{rows}</div>', unsafe_allow_html=True)
        if SEEDS_SUMMARY_PATH.exists():
            s = pd.read_csv(SEEDS_SUMMARY_PATH)
            row = s[(s["model"] == "decision_tree") & (s["eval_split"] == "test")]
            if len(row):
                r = row.iloc[0]
                res = [("F1", f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}"),
                       ("Recall", f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}"),
                       ("False alarms", f"{r['false_positive_rate_mean'] * 100:.3f}% "
                                        f"± {r['false_positive_rate_std'] * 100:.3f}")]
                rows = "".join(f"<div><span>{k}</span><span>{v}</span></div>" for k, v in res)
                st.markdown('<p class="nids-side-title">Held-out test results</p>'
                            '<p class="nids-side-note">Mean ± std over 3 random seeds</p>'
                            f'<div class="nids-spec">{rows}</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="nids-side-title">Limitations</p><ul class="nids-side-note">'
            "<li>Expects CICFlowMeter features from CICIDS2017-style traffic.</li>"
            "<li>Attack types missing from CICIDS2017 are usually missed: trained on "
            "Monday–Thursday, the model detected under 1% of Friday's PortScan and Bot "
            "flows.</li><li>A research prototype, not a production IDS.</li></ul>",
            unsafe_allow_html=True)

    st.subheader("1. Upload flow records")
    with st.container(border=True, key="upload_panel"):
        uploaded = st.file_uploader(
            "CSV file with the 78 CICIDS2017 feature columns (extra columns are ignored)",
            type=["csv"])
        col_a, col_b, _ = st.columns([1.2, 1.2, 1.6])
        with col_a:
            with st.container(key="btn_sample"):
                if SAMPLE_PATH.exists() and st.button("Use the sample file (1,000 test flows)",
                                                      width="stretch"):
                    st.session_state["use_sample"] = True
        with col_b:
            with st.container(key="btn_template"):
                template = pd.DataFrame(columns=features).to_csv(index=False).encode()
                st.download_button("Download an empty CSV template", template,
                                   file_name="nids_input_template.csv", mime="text/csv",
                                   width="stretch")
        with st.expander(f"Required columns ({len(features)}, in model order)"):
            st.dataframe(pd.DataFrame({"#": range(1, len(features) + 1), "Feature": features}),
                         hide_index=True, width="stretch")

    if uploaded is not None:
        st.session_state["use_sample"] = False
        file_bytes, source_name = uploaded.getvalue(), uploaded.name
    elif st.session_state.get("use_sample"):
        file_bytes, source_name = SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name
    else:
        st.info("Upload a CSV file or use the sample file to see predictions.")
        _footer(st)
        return

    try:
        with st.spinner("Checking the file and predicting..."):
            results, prepared = cached_run(file_bytes)
    except InputError as exc:
        st.error(f"**{source_name}: {exc.title}**")
        if exc.details:
            st.markdown("\n".join(f"- {d}" for d in exc.details))
        st.caption("The file must be a CSV with a header row containing all required columns "
                   "(see the list above or download the template).")
        _footer(st)
        return
    except MemoryError:
        st.error("The file is too large to process here. Split it into smaller files.")
        return

    notes = []
    if prepared.extra_columns:
        shown = ", ".join(f"'{c}'" for c in prepared.extra_columns[:8])
        more = "" if len(prepared.extra_columns) <= 8 else f" and {len(prepared.extra_columns) - 8} more"
        notes.append(f"{len(prepared.extra_columns)} extra column(s) ignored: {shown}{more}.")
    if prepared.reordered:
        notes.append("Columns were put into the model's feature order.")
    if prepared.filled_values:
        notes.append(f"{prepared.filled_values:,} missing or infinite value(s) in "
                     f"{prepared.rows_with_filled_values:,} row(s) were filled with the "
                     "training-set median, as during training.")

    st.subheader(f"2. Results for {source_name}")
    total = len(results)
    is_mal = (results["Prediction"] == "MALICIOUS").to_numpy()
    n_mal = int(is_mal.sum())
    n_ben = total - n_mal
    cards = [("kpi_total", "Total records", total, "All rows in the file", "total"),
             ("kpi_benign", "Benign records", n_ben, f"{n_ben / total:.1%} of records", "benign"),
             ("kpi_malicious", "Malicious records", n_mal, f"{n_mal / total:.1%} of records",
              "malicious")]
    for col, (key, label, value, share, cls) in zip(st.columns(3), cards):
        with col:
            with st.container(border=True, key=key):
                st.metric(label, f"{value:,}")
                st.markdown(f'<p class="nids-share {cls}">{share}</p>', unsafe_allow_html=True)

    agreement = label_agreement(results)
    if agreement is not None:
        notes.insert(0, f"The file has a Label column: predictions agree with it for "
                        f"{agreement:.2%} of records (the label is not used for prediction).")
    for n in notes:
        st.caption(n)

    with st.container(border=True, key="strip_panel"):
        st.markdown(traffic_strip_html(is_mal), unsafe_allow_html=True)

    with st.container(border=True, key="table_panel"):
        # A new key per file resets the filter to "All records" whenever a new file is loaded.
        file_key = hashlib.sha1(file_bytes).hexdigest()[:12]
        show = st.radio("Show", ["All records", "MALICIOUS only", "BENIGN only"],
                        horizontal=True, key=f"filter_{file_key}")
        table = results
        if show == "MALICIOUS only":
            table = results[results["Prediction"] == "MALICIOUS"]
        elif show == "BENIGN only":
            table = results[results["Prediction"] == "BENIGN"]
        first = ["Row", "Prediction", "P(malicious)", "Destination Port"]
        st.dataframe(
            styled_table(table), hide_index=True, width="stretch", height=420,
            column_order=first + [c for c in table.columns if c not in first],
            column_config={
                "P(malicious)": st.column_config.ProgressColumn(
                    "P(malicious)", min_value=0.0, max_value=1.0, format="%.4f",
                    help="Share of malicious training flows in the tree leaf this record "
                         "falls into. Above 0.5 means MALICIOUS."),
                "Row": st.column_config.NumberColumn("Row", format="%d"),
            })
        st.caption(f"Showing {len(table):,} of {total:,} records. Records with P(malicious) "
                   "above 0.5 are labelled MALICIOUS.")
        with st.container(key="btn_download"):
            st.download_button("Download predictions (CSV)", results.to_csv(index=False).encode(),
                               file_name=f"predictions_{Path(source_name).stem}.csv",
                               mime="text/csv", type="primary")
    _footer(st)


def _footer(st) -> None:
    st.markdown('<p class="nids-footer">CS-451 Artificial Intelligence, Track A project. '
                "Model: models/decision_tree.joblib. Dataset: CICIDS2017, Canadian Institute "
                "for Cybersecurity, University of New Brunswick.</p>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
