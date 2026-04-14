"""
app.py — Streamlit frontend for the Data Cleaning Agent.

Flow:
  1. User uploads a CSV / Excel file.
  2. App profiles the data and shows a preview + issue summary.
  3. User clicks "Run Cleaning Pipeline".
  4. The agent loop runs (with a live progress spinner).
  5. Results shown: before/after comparison, validation status, attempt log.
  6. Download buttons for cleaned CSV and HTML audit report.
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from agent.loop import run_cleaning_loop
from agent.profiler import profile
from agent.cleaner import normalize_columns
from llm.groq_client import GroqClient
from report.generator import generate_html_report, generate_text_report

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Data Cleaning Agent",
    page_icon="🧹",
    layout="wide",
)

st.title("🧹 Data Cleaning Agent")
st.caption("Powered by Groq · Llama 3.3 70B · pandera validation")


# ---------------------------------------------------------------------------
# Sidebar — configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        help="Leave blank to use GROQ_API_KEY from .env",
    )
    max_retries = st.slider("Max retries", min_value=1, max_value=5, value=3)
    iqr_multiplier = st.slider(
        "Outlier IQR multiplier", min_value=1.0, max_value=3.0, value=1.5, step=0.25,
        help="Fence = Q1 − k·IQR / Q3 + k·IQR. Default 1.5 is standard.",
    )
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown(
        "1. Profile → detect nulls, type issues, outliers, duplicates\n"
        "2. LLM generates pandas fix code\n"
        "3. Execute code safely\n"
        "4. Validate with pandera\n"
        "5. Retry up to N times on failure"
    )


# ---------------------------------------------------------------------------
# File upload
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload a CSV or Excel file",
    type=["csv", "xlsx", "xls"],
    help="Maximum recommended size: 50 MB",
)

if uploaded_file is None:
    st.info("Upload a file to get started.")
    st.stop()


# ---------------------------------------------------------------------------
# Load & profile
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataframe(file_bytes: bytes, filename: str) -> pd.DataFrame:
    if filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        df = pd.read_excel(io.BytesIO(file_bytes))
    return normalize_columns(df)


file_bytes = uploaded_file.read()
with st.spinner("Reading file…"):
    df_raw = load_dataframe(file_bytes, uploaded_file.name)

st.success(f"Loaded **{len(df_raw):,} rows × {len(df_raw.columns)} columns**")

with st.expander("📋 Raw data preview (first 50 rows)", expanded=False):
    st.dataframe(df_raw.head(50), width='stretch')

# Profile
with st.spinner("Profiling data…"):
    report = profile(df_raw, iqr_multiplier=iqr_multiplier)

st.subheader("🔍 Data Profile")
col1, col2, col3 = st.columns(3)
col1.metric("Rows", f"{report.row_count:,}")
col2.metric("Columns", report.column_count)
col3.metric("Duplicate rows", f"{report.duplicate_row_count:,}")

if report.column_issues:
    issue_rows = [
        {
            "Column": i.column,
            "Issue type": i.issue_type,
            **{k: str(v) for k, v in i.details.items()},
        }
        for i in report.column_issues
    ]
    st.dataframe(pd.DataFrame(issue_rows), width='stretch')
else:
    st.success("No column-level issues detected. Data looks clean!")

# ---------------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------------
st.divider()

run_btn = st.button(
    "🚀 Run Cleaning Pipeline",
    type="primary",
    disabled=not report.has_issues(),
    help="Disabled when no issues are found." if not report.has_issues() else "",
)

if not run_btn:
    st.stop()

# Instantiate LLM client
try:
    llm = GroqClient(api_key=api_key or None)
except ValueError as exc:
    st.error(f"**LLM initialisation error:** {exc}")
    st.stop()

# Run
with st.spinner("Running cleaning pipeline… (may take a few seconds per attempt)"):
    result = run_cleaning_loop(df_raw, llm_client=llm, max_retries=max_retries)
    report_html = generate_html_report(result, original_df_shape=df_raw.shape)
    report_txt  = generate_text_report(result, original_df_shape=df_raw.shape)

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
st.subheader("✅ Results" if result.success else "⚠️ Results (partial)")

if result.success:
    st.success(result.message)
else:
    st.warning(result.message)

if result.final_df is not None:
    col_a, col_b = st.columns(2)
    col_a.metric("Input rows", f"{len(df_raw):,}")
    col_b.metric("Output rows", f"{len(result.final_df):,}")

    with st.expander("📊 Cleaned data preview", expanded=True):
        st.dataframe(result.final_df.head(50), width='stretch')

# Attempt log
st.subheader(f"📝 Attempt Log ({result.attempt_count} attempt(s))")
for attempt in result.attempts:
    status_icon = "✅" if attempt.validation_result.passed else "❌"
    with st.expander(
        f"{status_icon} Attempt {attempt.attempt_number}", expanded=False
    ):
        st.markdown("**Profile issues found:**")
        if attempt.profile_report.column_issues:
            st.json(
                [i.__dict__ if hasattr(i, "__dict__") else i
                 for i in attempt.profile_report.column_issues]
            )
        else:
            st.write("None")

        st.markdown("**Generated code:**")
        st.code(
            attempt.clean_result.executed_code or attempt.generated_code,
            language="python",
        )

        if attempt.clean_result.error:
            st.error(f"Execution error:\n{attempt.clean_result.error}")

        st.markdown("**Validation:**")
        if attempt.validation_result.passed:
            st.success("Passed")
        else:
            for err in attempt.validation_result.errors:
                st.error(err)

# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
st.divider()
st.subheader("⬇️ Downloads")

dl_col1, dl_col2, dl_col3 = st.columns(3)

if result.final_df is not None:
    csv_bytes = result.final_df.to_csv(index=False).encode()
    dl_col1.download_button(
        label="📥 Download Cleaned CSV",
        data=csv_bytes,
        file_name="cleaned_data.csv",
        mime="text/csv",
    )

dl_col2.download_button(
    label="📄 Download Audit Report (HTML)",
    data=report_html.encode(),
    file_name="audit_report.html",
    mime="text/html",
)

dl_col3.download_button(
    label="📝 Download Quality Report (TXT)",
    data=report_txt.encode(),
    file_name="quality_report.txt",
    mime="text/plain",
)
