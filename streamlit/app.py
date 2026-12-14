"""
Streamlit user interface for scam detection and model evaluation.

The application initializes a ScamDetector and provides two tabs:

* Single Message: Accepts one message through a text area, sends it to the
  detector, and displays the prediction, detected intent, risk factors, and
  expandable AI reasoning.
* Dataset Evaluation: Accepts a CSV containing a text column (``text`` or
  ``message_text``) and a ``label`` column. The file is validated with
  specific, actionable error messages, previewed, and evaluated in batch.
  Results include accuracy, totals, per-class recall / F1, and a downloadable
  per-message results file.

Design and accessibility notes
------------------------------
* Typeface: Atkinson Hyperlegible, designed by the Braille Institute for
  maximum character legibility (helps low-vision readers).
* Colour: text/background pairs target WCAG AA contrast (>= 4.5:1).
* Meaning is never conveyed by colour alone: every verdict has an icon AND a
  text label, and per-row evaluation results use words ("Correct"/"Wrong").
* Results are announced to screen readers via ``role="status"`` live regions.
* Visible keyboard focus rings and ``prefers-reduced-motion`` are respected.
* All user/model supplied text is HTML-escaped before being injected into
  custom HTML, so a malicious message cannot inject markup.

Tip: also create ``.streamlit/config.toml`` (provided alongside this file) so
Streamlit's own widgets match the palette and stay in light mode.
"""

import html
import sys
from pathlib import Path

# Add the project root directory to Python path using pathlib
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import pandas as pd  # noqa: E402
from pandas.errors import EmptyDataError, ParserError  # noqa: E402

import streamlit as st  # noqa: E402
from evaluate import calculate_metrics  # noqa: E402
from llm.client import LLMServiceError  # noqa: E402
from pipeline.scam_detector.detector import ScamDetector  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_UPLOAD_MB = 10  # Reject very large files before parsing them
MAX_MESSAGE_CHARS = 5000  # Shows a live character counter in the text area
TEXT_COLUMN_CANDIDATES = ("text", "message_text")  # Accepted text column names
LABEL_COLUMN = "label"

SAMPLE_CSV = (
    "text,label\n"
    '"Congratulations! You won $1000. Click here to claim.",Scam\n'
    '"Hi, are we still meeting for lunch tomorrow?",Not Scam\n'
)

# ---------------------------------------------------------------------------
# Page setup (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Scam Detection",
    page_icon="🛡️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
# Design tokens live in CSS variables so the palette is easy to change.
# Palette: deep pine (brand), paper background, and three signal colours whose
# text/background pairs all meet WCAG AA contrast.
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400&display=swap');

:root {
  --pine: #0F3D3E;          /* brand / primary actions        */
  --pine-hover: #0B2E2F;
  --paper: #F4F6F5;         /* page background                */
  --surface: #FFFFFF;       /* cards                          */
  --ink: #1B2524;           /* body text  (15:1 on paper)     */
  --muted: #4A5A58;         /* secondary text (7:1 on paper)  */
  --line: #D5DDDB;          /* borders                        */
  --danger-bg: #FDECEA;  --danger-fg: #7A1710;  --danger-line: #B42318;
  --safe-bg:   #E6F4EA;  --safe-fg:   #0B4F2A;  --safe-line:   #1E7B45;
  --warn-bg:   #FFF3D6;  --warn-fg:   #5E3B00;  --warn-line:   #B26A00;
  --radius: 12px;
}

/* Typography: apply to text elements only (not spans, which hold icon fonts) */
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li,
.stApp label, .stApp button, .stApp textarea, .stApp input, .stApp td, .stApp th {
  font-family: 'Atkinson Hyperlegible', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp { background: var(--paper); color: var(--ink); }
.block-container { max-width: 1100px; padding-top: 2.5rem; padding-bottom: 4rem; }
h1, h2, h3 { color: var(--pine); letter-spacing: -0.01em; }
p, li, label { line-height: 1.6; }

/* Hero */
.hero { margin-bottom: 1.5rem; }
.hero h1 { font-size: 2.1rem; margin: 0 0 .25rem 0; padding: 0; }
.hero p  { color: var(--muted); font-size: 1.05rem; margin: 0; max-width: 62ch; }

/* Tabs */
button[role="tab"] { font-size: 1.05rem; font-weight: 700; color: var(--muted); }
button[role="tab"][aria-selected="true"] { color: var(--pine); }

/* Verdict banner: icon + text + colour (never colour alone) */
.verdict {
  display: flex; gap: .9rem; align-items: center;
  border-radius: var(--radius); border: 1px solid; border-left-width: 8px;
  padding: 1.1rem 1.25rem; margin-bottom: 1rem;
}
.verdict .icon  { font-size: 2rem; line-height: 1; }
.verdict .title { font-size: 1.35rem; font-weight: 700; margin: 0; }
.verdict .sub   { margin: 0; font-size: .95rem; }
.verdict.scam   { background: var(--danger-bg); color: var(--danger-fg); border-color: var(--danger-line); }
.verdict.safe   { background: var(--safe-bg);   color: var(--safe-fg);   border-color: var(--safe-line); }
.verdict.unsure { background: var(--warn-bg);   color: var(--warn-fg);   border-color: var(--warn-line); }

/* Info cards (intent / risk factors) */
.card {
  background: var(--surface); border: 1px solid var(--line);
  border-radius: var(--radius); padding: 1rem 1.25rem; margin-bottom: 1rem;
}
.card h3 { font-size: 1rem; margin: 0 0 .4rem 0; color: var(--muted); font-weight: 700; }
.card p, .card ul { margin: 0; color: var(--ink); }
.card ul { padding-left: 1.2rem; }

/* Metric tiles */
[data-testid="stMetric"] {
  background: var(--surface); border: 1px solid var(--line);
  border-radius: var(--radius); padding: .9rem 1.1rem;
}
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--pine); font-weight: 700; }

/* Inputs, uploader, expanders */
[data-testid="stFileUploaderDropzone"] {
  background: var(--surface); border: 2px dashed #8FA3A0; border-radius: var(--radius);
}
[data-testid="stExpander"] {
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
}
textarea { border-radius: 10px !important; font-size: 1.02rem !important; }

/* Primary buttons */
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--pine); border: 1px solid var(--pine); color: #FFFFFF;
  border-radius: 10px; font-weight: 700; padding: .55rem 1.4rem;
}
.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover { background: var(--pine-hover); }

/* Visible keyboard focus for every interactive element (WCAG 2.4.7) */
button:focus-visible, textarea:focus-visible, input:focus-visible,
[role="tab"]:focus-visible, [data-testid="stFileUploaderDropzone"]:focus-within {
  outline: 3px solid #1D6FEA !important; outline-offset: 2px !important;
}

/* Respect users who prefer reduced motion */
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; scroll-behavior: auto !important; }
}

/* Small screens: stack the verdict content */
@media (max-width: 640px) {
  .hero h1 { font-size: 1.6rem; }
  .verdict { flex-direction: column; align-items: flex-start; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading detector...")
def get_detector() -> ScamDetector:
    """Create the detector once and reuse it across reruns.

    Streamlit reruns this script on every interaction; caching avoids
    re-initialising the model client each time.
    """
    return ScamDetector()


def esc(value) -> str:
    """HTML-escape any value before placing it inside custom HTML."""
    return html.escape(str(value))


def render_verdict(label: str) -> None:
    """Show the prediction as a banner with icon, text and colour.

    ``role="status"`` makes screen readers announce the result when it appears.
    """
    styles = {
        "Scam": (
            "scam",
            "⚠️",
            "Likely a scam",
            "Do not click links or share personal details.",
        ),
        "Not Scam": (
            "safe",
            "✅",
            "Likely not a scam",
            "No strong scam signals were found.",
        ),
    }
    css_class, icon, title, sub = styles.get(
        label, ("unsure", "❓", "Uncertain", "Treat this message with caution.")
    )
    st.markdown(
        f"""
        <div class="verdict {css_class}" role="status" aria-live="polite">
          <span class="icon" aria-hidden="true">{icon}</span>
          <div>
            <p class="title">Prediction: {esc(label)} &mdash; {title}</p>
            <p class="sub">{sub}</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_card(title: str, body_html: str) -> None:
    """Render a titled card. ``body_html`` must already be escaped."""
    st.markdown(
        f'<section class="card" aria-label="{esc(title)}"><h3>{esc(title)}</h3>{body_html}</section>',
        unsafe_allow_html=True,
    )


def load_and_validate_csv(uploaded_file):
    """Parse and validate an uploaded CSV.

    Returns ``(df, text_col, errors, warnings)``. When ``errors`` is non-empty
    the dataset must not be used. Each message says what is wrong AND how to
    fix it, instead of surfacing a raw Python exception.
    """
    errors, warnings = [], []

    # 1. File size guard (checked before parsing to keep the app responsive)
    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        errors.append(
            f"The file is {size_mb:.1f} MB, which is over the {MAX_UPLOAD_MB} MB limit. "
            "Split it into smaller files or upload a sample of the rows."
        )
        return None, None, errors, warnings

    # 2. Parse, trying UTF-8 first (the most common encoding) then Latin-1
    try:
        df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="latin-1")
            warnings.append(
                "The file is not UTF-8 encoded, so it was read as Latin-1. "
                "Special characters may look wrong; re-save as UTF-8 for best results."
            )
        except (OSError, UnicodeError, ValueError):
            errors.append(
                "The file's text encoding could not be read. "
                "Re-save it as CSV UTF-8 from Excel or Google Sheets and upload it again."
            )
            return None, None, errors, warnings
    except EmptyDataError:
        errors.append(
            "The file is empty. Upload a CSV with a header row and at least one message."
        )
        return None, None, errors, warnings
    except ParserError as exc:
        errors.append(
            "The file could not be parsed as a CSV. Check for unclosed quotes or rows with "
            "a different number of columns. "
            f"Details: {exc}"
        )
        return None, None, errors, warnings
    except (OSError, UnicodeError, ValueError):
        errors.append(
            "This file could not be read. Make sure it is a comma-separated .csv file "
            "(not an Excel .xlsx renamed to .csv)."
        )
        return None, None, errors, warnings

    if df.empty:
        errors.append(
            "The file has a header row but no data rows. Add at least one message."
        )
        return None, None, errors, warnings

    # 3. Normalise headers so "Text", " label " etc. are accepted
    df.columns = [str(c).strip().lower() for c in df.columns]

    # 4. Find the text column and the label column
    text_col = next((c for c in TEXT_COLUMN_CANDIDATES if c in df.columns), None)
    missing = []
    if text_col is None:
        missing.append("a message column named 'text' or 'message_text'")
    if LABEL_COLUMN not in df.columns:
        missing.append("a column named 'label'")
    if missing:
        found = ", ".join(f"'{c}'" for c in df.columns) or "none"
        errors.append(
            f"Missing {' and '.join(missing)}. Columns found in your file: {found}. "
            "Rename the headers in the first row and upload again."
        )
        return None, None, errors, warnings

    # 5. Drop rows that cannot be evaluated, and tell the user how many
    before = len(df)
    df = df.dropna(subset=[text_col, LABEL_COLUMN])
    df = df[df[text_col].astype(str).str.strip() != ""]
    dropped = before - len(df)
    if dropped:
        warnings.append(
            f"{dropped} row(s) with an empty message or label were skipped."
        )
    if df.empty:
        errors.append(
            "Every row is missing a message or a label. Fill in both columns and try again."
        )
        return None, None, errors, warnings

    df = df.reset_index(drop=True)
    df[text_col] = df[text_col].astype(str)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip()
    return df, text_col, errors, warnings


# ---------------------------------------------------------------------------
# Detector (cached) with a friendly failure message
# ---------------------------------------------------------------------------
try:
    detector = get_detector()
except (LLMServiceError, RuntimeError, ValueError, OSError) as exc:
    st.error(
        "The scam detector could not start, so analysis is unavailable. "
        "Check your API key and configuration, then reload the page."
    )
    with st.expander("Technical details"):
        st.code(str(exc))
    st.stop()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <header class="hero">
      <h1>Scam Detection</h1>
      <p>Check a suspicious message in seconds, or measure how accurate the
      detector is on your own labelled dataset.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["Single message", "Dataset evaluation"])

# ---------------------------------------------------------------------------
# Tab 1: Single message analysis
# ---------------------------------------------------------------------------
with tab1:
    st.header("Analyze a message")

    # A form lets users submit with Ctrl/Cmd+Enter and avoids a rerun per keystroke
    with st.form("single_message_form", border=False):
        user_input = st.text_area(
            "Message to analyze",
            height=160,
            max_chars=MAX_MESSAGE_CHARS,
            placeholder="Example: Congratulations! You've won $1000. Click here to claim...",
            help="Paste the full text of the SMS, email or chat message.",
        )
        submitted = st.form_submit_button("Analyze message", type="primary")

    if submitted:
        if not user_input.strip():
            st.warning(
                "The message box is empty. Paste a message above, then select Analyze message."
            )
        else:
            try:
                with st.spinner("Analyzing message..."):
                    result = detector.detect(user_input)
            except (
                LLMServiceError,
                RuntimeError,
                ValueError,
                NotImplementedError,
            ) as exc:
                st.error(
                    "The analysis failed. Check your connection and try again. "
                    "If it keeps happening, the detector service may be unavailable."
                )
                with st.expander("Technical details"):
                    st.code(str(exc))
            else:
                label = result.get("label", "Uncertain")
                intent = result.get("intent", "Unknown")
                risk_factors = result.get("risk_factors", []) or []
                reasoning = result.get("reasoning", "No reasoning provided")

                render_verdict(label)

                col_left, col_right = st.columns([1, 1], gap="large")
                with col_left:
                    render_card("Detected intent", f"<p>{esc(intent)}</p>")
                with col_right:
                    if risk_factors:
                        items = "".join(f"<li>{esc(f)}</li>" for f in risk_factors)
                        render_card("Risk factors", f"<ul>{items}</ul>")
                    else:
                        render_card(
                            "Risk factors",
                            "<p>No specific risk factors were reported.</p>",
                        )

                with st.expander(
                    "How the detector reached this result", expanded=False
                ):
                    st.markdown(reasoning)

# ---------------------------------------------------------------------------
# Tab 2: Dataset evaluation
# ---------------------------------------------------------------------------
with tab2:
    st.header("Evaluate on a dataset")
    st.write(
        "Upload a CSV with a **text** (or **message_text**) column and a **label** column "
        f"(for example *Scam* or *Not Scam*). Maximum size: {MAX_UPLOAD_MB} MB."
    )
    st.download_button(
        "Download a sample CSV",
        data=SAMPLE_CSV,
        file_name="sample_dataset.csv",
        mime="text/csv",
        help="A two-row example showing the expected format.",
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Only .csv files are accepted.",
    )

    if uploaded_file is None:
        st.info("Upload a CSV file to begin.")
    else:
        df, text_col, errors, warnings = load_and_validate_csv(uploaded_file)

        # Show every problem so the user can fix them all in one go
        for message in errors:
            st.error(message)
        for message in warnings:
            st.warning(message)

        if not errors and df is not None and text_col is not None:
            st.success(f"Dataset ready: {len(df)} messages loaded.")

            # Preview with label balance, which helps interpret accuracy
            with st.expander("Preview data", expanded=False):
                st.dataframe(df.head(), use_container_width=True)
                st.caption(
                    "Label counts: "
                    + ", ".join(
                        f"{k}: {v}" for k, v in df[LABEL_COLUMN].value_counts().items()
                    )
                )

            limit = st.number_input(
                "Number of messages to evaluate",
                min_value=1,
                max_value=len(df),
                value=min(50, len(df)),
                help="Start small to test quickly; raise it to evaluate more of the dataset.",
            )

            if st.button("Evaluate dataset", type="primary"):
                messages = df[text_col].tolist()[: int(limit)]
                actual_labels = df[LABEL_COLUMN].tolist()[: int(limit)]

                try:
                    with st.spinner(f"Evaluating {len(messages)} messages..."):
                        predicted_results = detector.detect_batch(messages)
                        predicted_labels = [r["label"] for r in predicted_results]
                        results = calculate_metrics(actual_labels, predicted_labels)
                except (
                    LLMServiceError,
                    RuntimeError,
                    ValueError,
                    NotImplementedError,
                ) as exc:
                    st.error(
                        "The evaluation stopped before finishing. Try a smaller number of "
                        "messages, or check your connection and try again."
                    )
                    with st.expander("Technical details"):
                        st.code(str(exc))
                else:
                    # Keep results in session state so they survive reruns
                    st.session_state["eval_results"] = results
                    st.session_state["eval_table"] = pd.DataFrame(
                        {
                            "message": messages,
                            "actual": actual_labels,
                            "predicted": predicted_labels,
                            # Words instead of colour so the result is accessible
                            "result": [
                                (
                                    "Correct"
                                    if a.strip().lower() == p.strip().lower()
                                    else "Wrong"
                                )
                                for a, p in zip(actual_labels, predicted_labels)
                            ],
                        }
                    )

            # Display the most recent evaluation, if any
            results = st.session_state.get("eval_results")
            table = st.session_state.get("eval_table")
            if results is not None and table is not None:
                st.success("Evaluation completed.")

                m1, m2, m3 = st.columns(3)
                m1.metric("Overall accuracy", f"{results['accuracy']}%")
                m2.metric("Total predictions", results["total"])
                m3.metric("Correct predictions", results["correct"])

                st.subheader("Per-class metrics")
                class_table = pd.DataFrame(
                    [
                        {
                            "Class": str(name).title(),
                            "Recall (%)": m["recall"],
                            "F1-score (%)": m["f1_score"],
                        }
                        for name, m in results["class_metrics"].items()
                    ]
                )
                st.dataframe(class_table, hide_index=True, use_container_width=True)

                with st.expander("Message-by-message results", expanded=False):
                    st.dataframe(table, hide_index=True, use_container_width=True)

                st.download_button(
                    "Download results as CSV",
                    data=table.to_csv(index=False).encode("utf-8"),
                    file_name="evaluation_results.csv",
                    mime="text/csv",
                )
