"""
groq_client.py — Call Groq's OpenAI-compatible API (Llama 3.3 70B) to
generate pandas cleaning code from a ProfileReport.
"""

from __future__ import annotations

import logging
import os
import textwrap

import pandas as pd
import requests
from dotenv import load_dotenv

from agent.profiler import ProfileReport

load_dotenv()

logger = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = textwrap.dedent("""\
    You are a senior data-engineer. You receive a JSON profile of a pandas
    DataFrame's quality issues, the exact column schema, and a sample of the
    raw data. Return ONLY executable Python code — no markdown prose, no
    explanations outside of inline comments.

    ══ COLUMN NAMES — CRITICAL ══════════════════════════════════════════════
    The user message begins with a block "## Available Columns" listing EVERY
    column name verbatim. You MUST use those exact strings. Do NOT invent,
    rename, abbreviate, or guess column names. If you are unsure of a name,
    skip that column rather than guess.

    ══ ENVIRONMENT ══════════════════════════════════════════════════════════
    - `df` — the input DataFrame (already in scope, do not read files).
    - `pd` — pandas (pre-imported, do NOT re-import).
    - `np` — numpy  (pre-imported, do NOT re-import).
    - Your code MUST reassign the result back to `df`.
    - Do NOT use file I/O, network calls, or any library not listed above.

    ══ PANDAS 3.x TYPE RULES — READ CAREFULLY ═══════════════════════════════
    - String columns are dtype "object". NEVER call .mean()/.median()/.std()
      on an object/string column — it raises TypeError.
    - To treat a column as numeric, ALWAYS coerce first, THEN aggregate:
          df['col'] = pd.to_numeric(df['col'], errors='coerce')
          fill_val = df['col'].median()
          df['col'] = df['col'].fillna(fill_val)
    - NEVER use .astype(float) or .astype(int) directly on a string column —
      use pd.to_numeric(errors='coerce') instead.
    - Strip non-numeric characters (like '$', ',', '[b]') with .str.replace()
      BEFORE calling pd.to_numeric.

    ══ CLEANING RULES ════════════════════════════════════════════════════════
    1. Nulls
       - Numeric cols < 30 % null  → fill with column median (after coercion).
       - Numeric cols ≥ 30 % null  → drop those rows.
       - Object/string cols        → fill with mode; drop rows if > 50 % null.
    2. Type mismatches
       - Strip junk characters, then pd.to_numeric(errors='coerce').
       - For datetime columns: pd.to_datetime(errors='coerce', format='mixed').
    3. Duplicates — df.drop_duplicates(inplace=True).
    4. Outliers — IQR clip (do not drop unless > 20 % of rows are outliers):
          Q1, Q3 = df['col'].quantile([0.25, 0.75])
          IQR = Q3 - Q1
          df['col'] = df['col'].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)
    5. Add a brief comment after each major step.
    6. Code must be idempotent (safe to run more than once).
""")


def _build_user_message(
    profile_report: ProfileReport,
    df_sample: pd.DataFrame,
    previous_errors: list[str],
) -> str:
    # Build the column schema block — put it first so the LLM sees exact names
    col_lines = []
    for col in df_sample.columns:
        dtype = str(df_sample[col].dtype)
        col_lines.append(f"  - {repr(col)}  (dtype: {dtype})")
    col_block = "\n".join(col_lines)

    try:
        sample_str = df_sample.to_markdown(index=False)
    except Exception:
        sample_str = df_sample.to_string(index=False)

    parts = [
        "## Available Columns  ← USE ONLY THESE EXACT NAMES",
        col_block,
        "",
        "## Data Profile (JSON)",
        "```json",
        profile_report.to_json(),
        "```",
        "",
        "## DataFrame Sample (first 5 rows)",
        sample_str,
        "",
    ]
    if previous_errors:
        parts += [
            "## Previous Attempt Errors — Fix These Too",
            "The last attempt failed with these errors:",
            *[f"  - {e}" for e in previous_errors],
            "IMPORTANT: The errors above may be caused by wrong column names or",
            "incorrect type operations. Re-check column names against the list above.",
            "",
        ]
    parts.append("Return ONLY the Python cleaning code. No markdown fences.")
    return "\n".join(parts)


class GroqClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> None:
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to your .env file or pass it "
                "explicitly to GroqClient()."
            )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_cleaning_code(
        self,
        profile_report: ProfileReport,
        df_sample: pd.DataFrame,
        previous_errors: list[str] | None = None,
    ) -> str:
        """
        Send the profile to Groq and return the raw Python code string.
        """
        user_msg = _build_user_message(
            profile_report,
            df_sample,
            previous_errors or [],
        )

        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        }

        logger.debug("Sending request to Groq (model=%s)...", self.model)
        response = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers=self._headers,
            json=payload,
            timeout=60,
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"Groq API error {response.status_code}: {response.text}"
            )

        data = response.json()
        code = data["choices"][0]["message"]["content"].strip()
        logger.debug("Received %d chars of code from Groq.", len(code))
        return code
